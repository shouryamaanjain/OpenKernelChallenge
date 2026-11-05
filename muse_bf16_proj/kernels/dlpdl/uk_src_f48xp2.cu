
#define LAYER_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define LAYER_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define RD_NO_LEGACY 1
#define RD_ER4 1
#define RD_ESR 16
#define D9_LAYOUT 1
#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883) RDX(1, 1, 16, 1, 8, 9007199263129829) RDX(1, 1, 16, 1, 8, 9007199263130213) RDX(1, 1, 16, 1, 8, 9007199263130341)
#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4) X(32, 1, 3, 16, 16, 1, 4)
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#ifndef MUSE_HG2
#define MUSE_HG2
#define HG2(X, B, HG, HG8) const uint32_t HG = ((X) & 0x87878787u) + (B); \
const uint32_t HG8 = (__funnelshift_r((X), (X), 4) & 0x87878787u) + (B);
#endif
#ifndef RD_ESR
#define RD_ESR 32
#endif
#ifndef LAYER_WAIT
#define LAYER_WAIT()
#endif
#ifndef LAYER_TRIGGER
#define LAYER_TRIGGER()
#endif
namespace rd {
#define DEV __device__ __forceinline__
DEV uint4 ldw(const void* p) {
#ifdef RD_EVICT_FIRST
uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
uint4 v; asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p), "l"(pol));
#else
uint4 v; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
#endif
return v;
}
DEV uint4 ldx(const void* p) {
uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
DEV uint4 lde(const void* p) {
uint4 v; asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
return v;
}
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
__device__ __noinline__ void never() { asm volatile("trap;"); }
DEV void order_point(int m) {
uint32_t t; asm volatile("mov.u32 %0, %%clock;" : "=r"(t));
if ((t & (uint32_t)m) == 0x7fffffffu) never();
}
__host__ __device__ constexpr int red_bytes(int MT, int WK, int S, int RT, int WR, int OPT) {
return ((OPT & 4) && S > 1) ? (WK * WR * RT * MT * 32 + (S - 1) * (WR * RT * MT * 32 / S)) * 16
: (WK + S - 1) * WR * RT * MT * 32 * 16;
}
__host__ __device__ constexpr int smem_bytes(int MT, int WK, int S, int RT, int CP, int WR, int OPT) {
return red_bytes(MT, WK, S, RT, WR, OPT) + WK * WR * CP * RT * 1536;
}
__host__ __device__ constexpr int code_xj(long long c) {
return ((c >> 1) & 1) ? (((c >> 17) & 1) ? 3 : ((c >> 10) & 1) ? 2 : 1) : 0;
}
__host__ __device__ constexpr int code_wr(long long c) { return 1 << ((c >> 11) & 3); }
__host__ __device__ constexpr int code_cp(long long c) { return (c >> 3) & 3; }
__host__ __device__ constexpr int code_opt(long long c) { return ((c >> 6) & 15) | (((c >> 18) & 3) << 4) | (((c >> 20) & 1) << 6) | (((c >> 24) & 15) << 7) | (((c >> 21) & 1) << 11) | (((c >> 22) & 3) << 12) | (((c >> 28) & 1) << 14) | (((c >> 29) & 1) << 15) | (((c >> 30) & 1) << 16) | (int)(((c >> 53) & 1) << 30); }
__host__ __device__ constexpr int code_ob(long long c, int wk) {
return ((c >> 13) & 15) ? ((c >> 13) & 15) : ((c >> 2) & 1) ? (32 / (wk * code_wr(c)) > 1 ? 32 / (wk * code_wr(c)) : 1) : 1;
}
#ifdef RD_TL
__device__ long long rd_tl[16384 * 8];
#define RDT(k) if (threadIdx.x == 0) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); rd_tl[blockIdx.x * 8 + (k)] = t_; }
#else
#define RDT(k)
#endif
template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
__nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,
int m, int N, int K, int KB, uint32_t base4, int rs = 0) {
extern __shared__ __align__(16) float red[];
__shared__ __align__(8) uint64_t rbar;
constexpr bool NOOP = OPT & 1, LATE_ESC = OPT & 2, OWNER = (OPT & 4) && S > 1, NE = (OPT & 8) && ST == 1 && CP == 0;
constexpr bool OPD = OPT & 16;
constexpr bool NOEOP = OPT & 32;
constexpr bool XPF = OPT & 64;
constexpr bool AB_NOMMA = OPT & 128, AB_NODEC = OPT & 256, AB_NOX = OPT & 512;
constexpr bool F11 = OPT & 2048;
constexpr int F11A = (OPT >> 12) & 3;
constexpr bool F11_NOREC = F11A == 1, F11_NOPL = F11A == 2, F11_NOSC = F11A == 3;
constexpr bool DEFER = OPT & 16384;
constexpr bool ED = DEFER && !F11;
constexpr bool F11D = F11 && DEFER;
constexpr bool F11R = F11 && (OPT & 32768);
constexpr bool EH = !F11 && (OPT & 65536);
constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !(OPT & 512);
constexpr bool F11S = F11 && (OPT & 65536);
static_assert(!EH || (RT == 1 && CP == 0), "EH: RT 1, register path");
constexpr bool FX = !F11 && (OPT & 4096) && !(OPT & 8192);
constexpr bool VE = !F11 && (OPT & 8192) && !(OPT & 1024);
static_assert(!VE || RT == 1, "VE: RT 1");
constexpr bool VEI = VE && (OPT & 4096);
static_assert(!VEI || CP == 0, "VEI: register path");
static_assert(!FX || (RT == 1 && CP == 0), "FX: RT 1, register path");
constexpr bool ERI = FX || VEI;
constexpr int XB0 = 0;
constexpr bool AB_NOESC = (OPT & 1024) || F11 || ED || EH || FX || VE;
static_assert(!F11 || RT == 1, "F11: RT 1");
static_assert(!F11R || CP == 0, "F11R: register path");
constexpr int UB = F11 ? 1408 : EH ? 1552 : 1536;
constexpr int NW = WK * WR;
constexpr int NI = WR * RT * MT * 32;
constexpr int OWN = NI / S;
static_assert(!OWNER || NI % S == 0, "owner split");
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
const int wk = WR > 1 ? warp / WR : warp;
const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;
const int kb0 = (rank * KB) / S, KBc = ((rank + 1) * KB) / S - kb0;
const int u0 = (wk * KBc) / WK, nu = KUC ? KUC : ((wk + 1) * KBc) / WK - u0;
const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
RDT(0)
if constexpr (XPF) {
if (threadIdx.x == 0) {
const size_t xbytes = (size_t)m * K * 2;
const size_t chunk = ((xbytes + gridDim.x - 1) / gridDim.x + 15) & ~(size_t)15;
const size_t beg = (size_t)blockIdx.x * chunk;
if (beg < xbytes)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"((const char*)x + beg), "r"((uint32_t)(chunk < xbytes - beg ? chunk : xbytes - beg)) : "memory");
}
}
if (S > 1) {
if ((OWNER || rank == 0) && threadIdx.x == 0) {
mbar_init(rbar_s, 1);
mbar_expect_tx(rbar_s, (S - 1) * (OWNER ? OWN : NI) * 16);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
const uint32_t* escw = esc + ((size_t)blockIdx.x * NW + warp) * RD_ESR + (lane < RD_ESR ? lane : 0);
uint32_t er_ = 0xFFFFFFFFu;
if constexpr (!LATE_ESC && !ERI && !ED && !EH && !FX) { if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
const uint32_t f11_base = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + NW * CP * RT * 1536;
const uint32_t f11_stg = f11_base + warp * 2048;
const uint32_t f11_rec = f11_base + NW * 2048 + warp * rs;
auto f11_fetch = [&](const uint8_t* src) {
for (int c = lane; c < rs / 16; c += 32)
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(f11_rec + c * 16), "l"(src + c * 16) : "memory");
asm volatile("cp.async.commit_group;" ::: "memory");
};
if constexpr ((F11 || ED) && !F11_NOREC && !F11R) f11_fetch((const uint8_t*)esc + ((size_t)blockIdx.x * NW + warp) * rs);
if constexpr (KUC > 0 && !NOOP && !LATE_ESC && !NOEOP) order_point(m);
const size_t sstride = (size_t)gridDim.x * NW * RT * UB;
const int ub0 = UB + ((F11R || FX || VEI) ? rs : XB0);
const uint8_t* wl = (F11R || ERI) ? w + (size_t)gridDim.x * NW * ub0 + ((size_t)blockIdx.x * NW + warp) * UB + lane * 16 - sstride
: w + ((size_t)blockIdx.x * NW + warp) * RT * UB + lane * 16;
const uint8_t* wl0 = w + ((size_t)blockIdx.x * NW + warp) * ub0 + lane * 16;
const __nv_bfloat16* xl = x + (size_t)(kb0 + u0) * 64 + cc * 16;
const uint8_t* wrn = wl + (size_t)(CP > 0 ? CP : ST) * sstride;
const __nv_bfloat16* xrn = xl + (size_t)ST * 64;
int trow[MT];
#pragma unroll
for (int i = 0; i < MT; i++) trow[i] = min(8 * i + g, m - 1) * K;
uint4 wv[ST][RT][EH ? 4 : 3];
uint32_t fxw = 0;
uint4 xv[XJ ? 1 : ST][MT][2];
auto loadx = [&](int slot, int n) {
#pragma unroll
for (int i = 0; i < MT; i++) {
if constexpr (AB_NOX) {
xv[slot][i][0] = xv[slot][i][1] = make_uint4(0x3f803f80u + n, 0x3f803f80u, 0x3f803f80u, 0x3f803f80u);
} else {
const __nv_bfloat16* q = xl + trow[i] + n * 64;
xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
}
}
};
const uint32_t ring = (uint32_t)__cvta_generic_to_shared(red) + red_bytes(MT, WK, S, RT, WR, OPT) + warp * CP * RT * 1536;
auto issue_w = [&](int n) {
#pragma unroll
for (int r = 0; r < RT; r++) {
const uint8_t* p = wl + (size_t)n * sstride + r * UB;
const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * 1536 + lane * 16;
if constexpr (F11) {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
if (lane < 24) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
} else {
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
}
}
};
auto load = [&](int slot, int n) {
if constexpr (CP == 0) {
#pragma unroll
for (int r = 0; r < RT; r++) {
const uint8_t* p = ((F11R || ERI) && n == 0) ? wl0 : wl + (size_t)n * sstride + r * UB;
wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512);
if constexpr (F11) {
uint32_t c0, c1, c2;
asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "l"(p - lane * 8 + 1024));
asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];" : "=r"(c2) : "l"(p - lane * 12 + 1280));
wv[slot][r][2] = make_uint4(c0, c1, c2, 0u);
} else {
wv[slot][r][2] = ldw(p + 1024);
if constexpr (EH) wv[slot][r][EH ? 3 : 2] = ldw(p - lane * 16 + 1536);
}
}
}
if (!XJ) loadx(slot, n);
};
auto issue_wn = [&](int n) {
#pragma unroll
for (int r = 0; r < RT; r++) {
const uint8_t* p = wrn + r * UB;
const uint32_t d = ring + ((n % (CP > 0 ? CP : 1)) * RT + r) * 1536 + lane * 16;
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d), "l"(p) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 512), "l"(p + 512) : "memory");
asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + 1024), "l"(p + 1024) : "memory");
}
wrn += sstride;
};
auto load_n = [&](int slot) {
if constexpr (CP == 0) {
#pragma unroll
for (int r = 0; r < RT; r++) {
const uint8_t* p = wrn + r * UB;
wv[slot][r][0] = ldw(p); wv[slot][r][1] = ldw(p + 512); wv[slot][r][2] = ldw(p + 1024);
}
wrn += sstride;
}
#pragma unroll
for (int i = 0; i < MT; i++) {
const __nv_bfloat16* q = xrn + trow[i];
xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
}
xrn += 64;
};
if constexpr (CP > 0) {
#pragma unroll
for (int c = 0; c < CP; c++) {
if (c < nu) issue_w(c);
asm volatile("cp.async.commit_group;" ::: "memory");
}
}
if constexpr (CP > 0 || !XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
#pragma unroll
for (int s = 0; s < ST; s++) {
if (s < nu) load(s, s);
if (F11R && !F11_NOREC && s == 0) f11_fetch(wl0 - lane * 16 + UB);
if (FX && s == 0 && lane < rs / 4) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(fxw) : "l"(wl0 - lane * 12 + UB));
if (VEI && s == 0 && lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(wl0 - lane * 12 + UB));
}
if constexpr (CP == 0 && XJ) { LAYER_WAIT(); LAYER_TRIGGER(); }
if constexpr (!NOOP) order_point(m);
if constexpr (LATE_ESC && !ERI && !ED && !EH && !FX) { if (lane < RD_ESR) asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(er_) : "l"(escw)); }
const uint2 er = make_uint2(er_, 0u);
float acc[RT][MT][4];
#pragma unroll
for (int r = 0; r < RT; r++)
#pragma unroll
for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
int eidx = 0;
if constexpr (!F11 && (OPT & 8192) && (OPT & 1024)) { if (__shfl_sync(0xffffffffu, er.x, 0) == 0x7ffffffeu) never(); }
uint32_t f11_cnt = 0, f11_off = 0, xr[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
const uint32_t b7 = base4 & 0x7Fu;
auto f11_scatter = [&](int n) {
const uint32_t on = __shfl_sync(0xffffffffu, f11_off, n & 15), cn = __shfl_sync(0xffffffffu, f11_cnt, n & 15);
const uint32_t pl = f11_stg + (n & 1) * 1024;
for (uint32_t i0 = 0; i0 < cn; i0 += 32) {
if (i0 + lane < cn) {
uint32_t rec;
asm volatile("ld.shared.u16 %0, [%1];" : "=r"(rec) : "r"(f11_rec + 16 + 2 * (on + i0 + lane)) : "memory");
const uint32_t q = (rec >> 7) & 7;
const uint32_t xo = (b7 ^ (b7 - 59u + (rec >> 10))) & 0x7Fu;
asm volatile("st.shared.u8 [%0], %1;" :: "r"(pl + (q >> 2) * 512 + (rec & 31) * 16 + (q & 3) * 4 + ((rec >> 5) & 3)), "r"(xo) : "memory");
}
}
};
auto f11_read = [&](int n) {
const uint32_t pl = f11_stg + (n & 1) * 1024 + lane * 16;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[0]), "=r"(xr[1]), "=r"(xr[2]), "=r"(xr[3]) : "r"(pl) : "memory");
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(xr[4]), "=r"(xr[5]), "=r"(xr[6]), "=r"(xr[7]) : "r"(pl + 512) : "memory");
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(pl), "r"(0u) : "memory");
asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(pl + 512), "r"(0u) : "memory");
};
if constexpr (F11 && !F11_NOREC && !F11D) {
#pragma unroll
for (int i = 0; i < 4; i++) asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" :: "r"(f11_stg + i * 512 + lane * 16), "r"(0u) : "memory");
asm volatile("cp.async.wait_all;" ::: "memory");
__syncwarp();
if (lane < 16) asm volatile("ld.shared.u8 %0, [%1];" : "=r"(f11_cnt) : "r"(f11_rec + lane) : "memory");
uint32_t inc = f11_cnt;
#pragma unroll
for (int d = 1; d < 16; d <<= 1) { const uint32_t t = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += t; }
f11_off = inc - f11_cnt;
if constexpr (!F11_NOPL) {
if constexpr (!F11_NOSC) f11_scatter(0);
__syncwarp();
f11_read(0);
}
}
auto step = [&](const int s, const int n) {
uint32_t b[MT][8];
auto take_x = [&]() {
constexpr int XS_ = XJ ? 0 : 1;
#pragma unroll
for (int i = 0; i < MT; i++) {
const int xs_ = XS_ * s;
b[i][0] = xv[xs_][i][0].x; b[i][1] = xv[xs_][i][0].y; b[i][2] = xv[xs_][i][0].z; b[i][3] = xv[xs_][i][0].w;
b[i][4] = xv[xs_][i][1].x; b[i][5] = xv[xs_][i][1].y; b[i][6] = xv[xs_][i][1].z; b[i][7] = xv[xs_][i][1].w;
}
};
if constexpr (XJ == 2 || (XJ == 3 && !NE)) loadx(0, n);
uint4 cur[NE ? RT : 1][EH ? 4 : 3];
if constexpr (NE) {
if constexpr (!XJ) take_x();
#pragma unroll
for (int r = 0; r < RT; r++) { cur[r][0] = wv[s][r][0]; cur[r][1] = wv[s][r][1]; cur[r][2] = wv[s][r][2]; if constexpr (EH) cur[r][EH ? 3 : 2] = wv[s][r][EH ? 3 : 2]; }
if (n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }
if constexpr (XJ == 3) loadx(0, n);
if constexpr (!NOOP) order_point(m);
}
if constexpr (CP > 0) {
asm volatile("cp.async.wait_group %0;" :: "n"(CP - 1) : "memory");
#pragma unroll
for (int r = 0; r < RT; r++) {
const uint32_t sb = ring + ((n % CP) * RT + r) * 1536 + lane * 16;
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][0].x), "=r"(wv[s][r][0].y), "=r"(wv[s][r][0].z), "=r"(wv[s][r][0].w) : "r"(sb) : "memory");
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][1].x), "=r"(wv[s][r][1].y), "=r"(wv[s][r][1].z), "=r"(wv[s][r][1].w) : "r"(sb + 512) : "memory");
if constexpr (F11) {
uint32_t c0, c1, c2;
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(sb - lane * 8 + 1024) : "memory");
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(c2) : "r"(sb - lane * 12 + 1280) : "memory");
wv[s][r][2] = make_uint4(c0, c1, c2, 0u);
} else {
asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(wv[s][r][2].x), "=r"(wv[s][r][2].y), "=r"(wv[s][r][2].z), "=r"(wv[s][r][2].w) : "r"(sb + 1024) : "memory");
}
}
}
uint32_t a[RT][16];
#pragma unroll
for (int r = 0; r < RT; r++) {
const uint4* u_ = NE ? cur[NE ? r : 0] : wv[s][r];
if constexpr (F11) {
const uint32_t cA0 = u_[2].x, cA1 = u_[2].y, cB = u_[2].z;
uint32_t h[8];
h[0] = (cA0 & 0x83838383u) + base4; h[1] = (__funnelshift_r(cA0, cA0, 3) & 0x83838383u) + base4;
h[2] = (cA1 & 0x83838383u) + base4; h[3] = (__funnelshift_r(cA1, cA1, 3) & 0x83838383u) + base4;
h[4] = (cB & 0x83838383u) + base4;  h[5] = (__funnelshift_r(cB, cB, 3) & 0x83838383u) + base4;
h[6] = ((__funnelshift_r(cA0, cA0, 5) & 0x03030303u) + base4) | (__funnelshift_l(cB, cB, 2) & 0x80808080u);
h[7] = ((__funnelshift_r(cA1, cA1, 5) & 0x03030303u) + base4) | (__funnelshift_l(cB, cB, 1) & 0x80808080u);
#pragma unroll
for (int q = 0; q < 8; q++) h[q] ^= xr[q];
const uint32_t lgF[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
const uint32_t lg8F[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
if constexpr (F11S) {
#pragma unroll
for (int st = 0; st < 4; st++) { h[2 * st] -= (lgF[st] >> 7) & 0x01010101u; h[2 * st + 1] -= (lg8F[st] >> 7) & 0x01010101u; }
}
#pragma unroll
for (int st = 0; st < 4; st++) {
a[r][4 * st + 0] = prmt(lgF[st], h[2 * st], 0x5140);
a[r][4 * st + 1] = prmt(lg8F[st], h[2 * st + 1], 0x5140);
a[r][4 * st + 2] = prmt(lgF[st], h[2 * st], 0x7362);
a[r][4 * st + 3] = prmt(lg8F[st], h[2 * st + 1], 0x7362);
}
continue;
}
const uint32_t lg[4] = {u_[0].x, u_[0].y, u_[0].z, u_[0].w};
const uint32_t lg8[4] = {u_[1].x, u_[1].y, u_[1].z, u_[1].w};
const uint32_t cw[4] = {u_[2].x, u_[2].y, u_[2].z, u_[2].w};
#pragma unroll
for (int st = 0; st < 4; st++) {
uint32_t hg, hg8;
if constexpr (AB_NODEC) {
a[r][4 * st + 0] = lg[st]; a[r][4 * st + 1] = lg8[st]; a[r][4 * st + 2] = cw[st]; a[r][4 * st + 3] = lg[st] + cw[st];
continue;
}
if (D9) {
hg = (cw[st] & 0x87878787u) + base4;
hg8 = (__funnelshift_r(cw[st], cw[st], 4) & 0x87878787u) + base4;
} else {
HG2(cw[st], base4, hs_, hs8_)
hg = hs_; hg8 = hs8_;
}
a[r][4 * st + 0] = prmt(lg[st], hg, 0x5140);
a[r][4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
a[r][4 * st + 2] = prmt(lg[st], hg, 0x7362);
a[r][4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
}
if constexpr (EH) {
const uint4 hd = u_[EH ? 3 : 2];
const uint32_t cnt = hd.x & 0xFFFFu;
if (cnt) {
const uint32_t rec7[7] = {hd.x >> 16, hd.y & 0xFFFFu, hd.y >> 16, hd.z & 0xFFFFu, hd.z >> 16, hd.w & 0xFFFFu, hd.w >> 16};
const uint32_t b7e = base4 & 0x7Fu;
#pragma unroll
for (int j = 0; j < 7; j++) {
if ((uint32_t)j < cnt && lane == (int)(rec7[j] & 31u)) {
const uint32_t e = (rec7[j] >> 5) & 31u, e7 = b7e + 8u - (rec7[j] >> 10), sh = (e & 1u) ? 24u : 8u;
#pragma unroll
for (int q2 = 0; q2 < 16; q2++)
if ((uint32_t)q2 == (e >> 1)) a[r][q2] = (a[r][q2] & ~(0x7Fu << sh)) | (e7 << sh);
}
}
}
}
}
if constexpr (FX) {
if (n == 0) {
const uint32_t cnt = __shfl_sync(0xffffffffu, fxw, 0);
const uint32_t b7f = base4 & 0x7Fu;
for (uint32_t j = 1; j <= cnt; j++) {
const uint32_t rr = __shfl_sync(0xffffffffu, fxw, j);
if (g == (int)(rr & 7u)) {
const uint32_t hbv = (rr >> 14) & 0xFFu, lbv = (rr >> 22) & 0xFFu, kk = (rr >> 4) & 1023u;
const float wv_ = __uint_as_float(((hbv << 8) | lbv) << 16);
const float vv_ = __uint_as_float(((((hbv & 0x80u) | b7f) << 8) | lbv) << 16);
const int hh = (rr >> 3) & 1;
const __nv_bfloat16* xk = x + (size_t)(kb0 + u0) * 64 + kk;
#pragma unroll
for (int i = 0; i < MT; i++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int t = 8 * i + 2 * cc + e;
if (t < m) {
unsigned short xs;
asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(xk + (size_t)t * K));
const float xf = __uint_as_float((uint32_t)xs << 16);
acc[0][i][hh * 2 + e] = fmaf(xf, -vv_, fmaf(xf, wv_, acc[0][i][hh * 2 + e]));
}
}
}
}
}
}
if constexpr (OPD) order_point(m);
if (XJ == 1) loadx(0, n);
if constexpr (!NE || XJ) take_x();
if constexpr (CP > 0) {
if (n + CP < nu) { if constexpr (LEAN) issue_wn(n + CP); else issue_w(n + CP); }
asm volatile("cp.async.commit_group;" ::: "memory");
}
if constexpr (!NE) {
if (n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }
if constexpr (!NOOP) order_point(m);
}
#pragma unroll
for (int r = 0; r < RT; r++) {
if constexpr (AB_NOESC) break;
while ((rnext & 0xFFu) == (uint32_t)(n * RT + r)) {
const uint32_t r0 = rnext;
const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
const uint32_t hbv = (r0 >> 18) & 0xFFu;
if (lane == L) {
#pragma unroll
for (int q2 = 0; q2 < 16; q2++)
if (q2 == (e >> 1)) a[r][q2] = (e & 1) ? ((a[r][q2] & 0x00FFFFFFu) | (hbv << 24)) : ((a[r][q2] & 0xFFFF00FFu) | (hbv << 8));
}
eidx++;
rnext = eidx < RD_ESR ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
}
}
#pragma unroll
for (int st = 0; st < 4; st++)
#pragma unroll
for (int r = 0; r < RT; r++)
#pragma unroll
for (int i = 0; i < MT; i++) {
if constexpr (AB_NOMMA) {
const uint32_t h = a[r][4 * st] ^ a[r][4 * st + 1] ^ a[r][4 * st + 2] ^ a[r][4 * st + 3] ^ b[i][2 * st] ^ b[i][2 * st + 1];
acc[r][i][0] = __int_as_float(__float_as_int(acc[r][i][0]) ^ (int)(h & 0x0F0F0F0Fu));
} else {
mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
}
}
if constexpr (F11 && !F11D && !F11_NOREC && !F11_NOPL) {
if (n + 1 < nu) {
if constexpr (!F11_NOSC) f11_scatter(n + 1);
__syncwarp();
f11_read(n + 1);
}
}
};
auto f11d_pass = [&]() {
asm volatile("cp.async.wait_all;" ::: "memory");
__syncwarp();
uint32_t c0, c1;
asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(c0), "=r"(c1) : "r"(f11_rec) : "memory");
const uint64_t c64 = ((uint64_t)c1 << 32) | c0;
const uint32_t cnt = (uint32_t)(c64 >> (8 * g)) & 0xFFu;
uint32_t pre = 0;
#pragma unroll
for (int q = 0; q < 7; q++) pre += (q < g) ? (uint32_t)(c64 >> (8 * q)) & 0xFFu : 0u;
const bool split = m <= 2;
const uint32_t j0 = split ? (uint32_t)cc : 0u, js = split ? 4u : 1u;
const __nv_bfloat16* xb = x + (size_t)(kb0 + u0) * 64;
float sc[MT][4];
#pragma unroll
for (int i = 0; i < MT; i++) sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
for (uint32_t j = j0; j < cnt; j += js) {
uint32_t r;
asm volatile("ld.shared.u32 %0, [%1];" : "=r"(r) : "r"(f11_rec + 16 + 4 * (pre + j)) : "memory");
const uint32_t hh = r & 1u, k = (r >> 1) & 0x1FFFu, sg = (r >> 21) & 1u, lbv = (r >> 22) & 0xFFu;
const uint32_t e7 = (r >> 14) & 127u;
const float wv = __uint_as_float(((sg << 15) | (e7 << 8) | lbv) << 16);
const float vv = __uint_as_float(((sg << 15) | (b7 << 8) | lbv) << 16);
#pragma unroll
for (int i = 0; i < MT; i++)
#pragma unroll
for (int e = 0; e < 2; e++) {
const int t = split ? e : 8 * i + 2 * cc + e;
if (t < m) {
unsigned short xs;
asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xs) : "l"(xb + (size_t)t * K + k));
const float xf = __uint_as_float((uint32_t)xs << 16);
float& d = sc[i][hh * 2 + e];
d = fmaf(xf, wv, d);
d = fmaf(xf, -vv, d);
}
}
}
if (split) {
#pragma unroll
for (int q = 0; q < 4; q++) { sc[0][q] += __shfl_xor_sync(0xffffffffu, sc[0][q], 1); sc[0][q] += __shfl_xor_sync(0xffffffffu, sc[0][q], 2); }
if (cc == 0) { acc[0][0][0] += sc[0][0]; acc[0][0][1] += sc[0][1]; acc[0][0][2] += sc[0][2]; acc[0][0][3] += sc[0][3]; }
} else {
#pragma unroll
for (int i = 0; i < MT; i++) { acc[0][i][0] += sc[i][0]; acc[0][i][1] += sc[i][1]; acc[0][i][2] += sc[i][2]; acc[0][i][3] += sc[i][3]; }
}
};
if constexpr (KUC > 0) {
static_assert(KUC % ST == 0, "KUC: whole ST groups");
#pragma unroll 1
for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
for (int s = 0; s < ST; s++) step(s, n0 + s);
if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); }
}
} else {
for (int n0 = 0; n0 < nu; n0 += ST) {
#pragma unroll
for (int s = 0; s < ST; s++) {
if (n0 + s >= nu) break;
step(s, n0 + s);
}
if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); }
}
}
#if defined(RD_PROBE_LATEWAIT) && defined(RD_ER4)
if constexpr (AB_NOESC && !VE) { if (er.x == 0x7ffffffeu) never(); }
#endif
if constexpr (VE) {
const uint32_t vr = er.x;
const uint32_t valid = __ballot_sync(0xffffffffu, lane < RD_ESR && vr != 0xFFFFFFFFu);
const int ne = __popc(valid);
const uint32_t b7v = base4 & 0x7Fu;
const __nv_bfloat16* xk0 = x + (size_t)(kb0 + u0) * 64;
for (int j0 = 0; j0 < ne; j0 += 8) {
const uint32_t ra = __shfl_sync(0xffffffffu, vr, (j0 + cc) & 31), rb = __shfl_sync(0xffffffffu, vr, (j0 + cc + 4) & 31);
const bool va = j0 + cc < ne, vb = j0 + cc + 4 < ne;
uint32_t A[4];
auto pairof = [&](uint32_t r) {
const uint32_t hb = (r >> 14) & 0xFFu, lb = (r >> 22) & 0xFFu;
const uint32_t w = (hb << 8) | lb, nv = (((hb & 0x80u) ^ 0x80u) << 8) | (b7v << 8) | lb;
return w | (nv << 16);
};
const uint32_t pa = pairof(ra), pb = pairof(rb);
A[0] = (va && (int)(ra & 15u) == g) ? pa : 0u;
A[1] = (va && (int)(ra & 15u) == g + 8) ? pa : 0u;
A[2] = (vb && (int)(rb & 15u) == g) ? pb : 0u;
A[3] = (vb && (int)(rb & 15u) == g + 8) ? pb : 0u;
const uint32_t ka = (ra >> 4) & 1023u, kbb = (rb >> 4) & 1023u;
#pragma unroll
for (int i = 0; i < MT; i++) {
const int t = 8 * i + g;
unsigned short xa = 0, xb = 0;
if (va && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xa) : "l"(xk0 + (size_t)t * K + ka));
if (vb && t < m) asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(xb) : "l"(xk0 + (size_t)t * K + kbb));
const uint32_t b0 = (uint32_t)xa | ((uint32_t)xa << 16), b1 = (uint32_t)xb | ((uint32_t)xb << 16);
mma16816(acc[0][i], A, b0, b1);
}
}
}
RDT(2)
if constexpr (CP > 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
float4* r4 = (float4*)red;
#pragma unroll
for (int r = 0; r < RT; r++)
#pragma unroll
for (int i = 0; i < MT; i++) r4[warp * (RT * MT * 32) + (r * MT + i) * 32 + lane] = make_float4(acc[r][i][0], acc[r][i][1], acc[r][i][2], acc[r][i][3]);
if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
__syncthreads();
RDT(3)
for (int idx = threadIdx.x; idx < NI; idx += NW * 32) {
float4 v = r4[idx];
#pragma unroll
for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
if constexpr (OWNER) {
const int o = idx / OWN;
if (rank != o) {
uint32_t dst, bar;
const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + (rank < o ? rank : rank - 1) * OWN + idx % OWN);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
continue;
}
mbar_wait_cl(rbar_s, 0);
#pragma unroll
for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
} else {
if (S > 1 && rank > 0) {
uint32_t dst, bar;
const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * NI + idx);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
continue;
}
if (S > 1) {
mbar_wait_cl(rbar_s, 0);
#pragma unroll
for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
}
}
const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }
}
RDT(4)
}
template <int MT, int S, int WK>
__global__ void __launch_bounds__(WK * 32) rr(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
float* __restrict__ out, const uint32_t* __restrict__ esc,
int m, int N, int K, int KB, uint32_t base4, uint32_t base4b) {
constexpr int KU = 128 / S / WK;
constexpr int NU = 2 * KU;
extern __shared__ __align__(16) float red[];
__shared__ __align__(8) uint64_t rbar;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
const int strip = blockIdx.x / S, rank = blockIdx.x % S;
const int kbs = (rank * WK + warp) * KU;
const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
const uint4 er = lde(esc + (((size_t)blockIdx.x * WK + warp) * 32 + lane) * 4);
const size_t sstride = (size_t)gridDim.x * WK * 1536;
const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 1536 + lane * 16;
uint4 wv[NU][3];
uint4 xv[KU][MT][2];
#pragma unroll
for (int n = 0; n < NU; n++) {
const uint8_t* p = wl + (size_t)n * sstride;
wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024);
}
#pragma unroll
for (int j = 0; j < KU; j++)
#pragma unroll
for (int i = 0; i < MT; i++) {
const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
}
order_point(m);
if (S > 1) {
if (rank == 0 && threadIdx.x == 0) {
mbar_init(rbar_s, 1);
mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
float acc[MT][4];
#pragma unroll
for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
uint32_t rnext = __shfl_sync(0xffffffffu, er.x, 0);
int eidx = 0;
#pragma unroll
for (int n = 0; n < NU; n++) {
const uint32_t b4 = (n & 1) ? base4b : base4;
uint32_t a[16];
const uint32_t lg[4] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w};
const uint32_t lg8[4] = {wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w};
const uint32_t cw[4] = {wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w};
#pragma unroll
for (int st = 0; st < 4; st++) {
HG2(cw[st], b4, hg, hg8)
a[4 * st + 0] = prmt(lg[st], hg, 0x5140);
a[4 * st + 1] = prmt(lg8[st], hg8, 0x5140);
a[4 * st + 2] = prmt(lg[st], hg, 0x7362);
a[4 * st + 3] = prmt(lg8[st], hg8, 0x7362);
}
while ((rnext & 0xFFu) == (uint32_t)n) {
const uint32_t r0 = rnext, lbv = __shfl_sync(0xffffffffu, er.y, eidx) & 0xFFu;
const int L = (r0 >> 8) & 31, e = (r0 >> 13) & 31;
const uint32_t wvv = (((r0 >> 18) & 0xFFu) << 8) | lbv;
if (lane == L) {
#pragma unroll
for (int q2 = 0; q2 < 16; q2++)
if (q2 == (e >> 1)) a[q2] = (e & 1) ? ((a[q2] & 0x0000FFFFu) | (wvv << 16)) : ((a[q2] & 0xFFFF0000u) | wvv);
}
eidx++;
rnext = eidx < 32 ? __shfl_sync(0xffffffffu, er.x, eidx & 31) : 0xFFFFFFFFu;
}
#pragma unroll
for (int st = 0; st < 4; st++)
#pragma unroll
for (int i = 0; i < MT; i++) {
const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
}
}
float4* r4 = (float4*)red;
#pragma unroll
for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
__syncthreads();
for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
float4 v = r4[idx];
#pragma unroll
for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
if (S > 1 && rank > 0) {
uint32_t dst, bar;
const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
continue;
}
if (S > 1) {
mbar_wait_cl(rbar_s, 0);
#pragma unroll
for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
}
const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
}
}
template <int MT, int S, int WK>
__global__ void __launch_bounds__(WK * 32) rrb(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
float* __restrict__ out, int m, int N, int K) {
constexpr int KU = 128 / S / WK;
constexpr int NU = 2 * KU;
extern __shared__ __align__(16) float red[];
__shared__ __align__(8) uint64_t rbar;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
const int strip = blockIdx.x / S, rank = blockIdx.x % S;
const int kbs = (rank * WK + warp) * KU;
const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
const size_t sstride = (size_t)gridDim.x * WK * 2048;
const uint8_t* wl = w + ((size_t)blockIdx.x * WK + warp) * 2048 + lane * 64;
uint4 wv[NU][4];
uint4 xv[KU][MT][2];
#pragma unroll
for (int n = 0; n < NU; n++) {
const uint8_t* p = wl + (size_t)n * sstride;
wv[n][0] = ldw(p); wv[n][1] = ldw(p + 16); wv[n][2] = ldw(p + 32); wv[n][3] = ldw(p + 48);
}
#pragma unroll
for (int j = 0; j < KU; j++)
#pragma unroll
for (int i = 0; i < MT; i++) {
const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
}
order_point(m);
if (S > 1) {
if (rank == 0 && threadIdx.x == 0) {
mbar_init(rbar_s, 1);
mbar_expect_tx(rbar_s, (S - 1) * 32 * MT * 16);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
float acc[MT][4];
#pragma unroll
for (int i = 0; i < MT; i++) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
#pragma unroll
for (int n = 0; n < NU; n++) {
const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,
wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};
#pragma unroll
for (int st = 0; st < 4; st++)
#pragma unroll
for (int i = 0; i < MT; i++) {
const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
mma16816(acc[i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
}
}
float4* r4 = (float4*)red;
#pragma unroll
for (int i = 0; i < MT; i++) r4[(warp * MT + i) * 32 + lane] = make_float4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
__syncthreads();
for (int idx = threadIdx.x; idx < MT * 32; idx += WK * 32) {
float4 v = r4[idx];
#pragma unroll
for (int q = 1; q < WK; q++) { const float4 u = r4[q * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
if (S > 1 && rank > 0) {
uint32_t dst, bar;
const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + (WK + rank - 1) * MT * 32 + idx);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(0));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(0));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
continue;
}
if (S > 1) {
mbar_wait_cl(rbar_s, 0);
#pragma unroll
for (int q = 0; q < S - 1; q++) { const float4 u = r4[(WK + q) * MT * 32 + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
}
const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
}
}
template <int MT, int S, int WK, int P, int OPT = 0>
__global__ void __launch_bounds__(WK * 32) rrt(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
float* __restrict__ out, int m, int N, int K) {
constexpr int KU = 128 / S / WK;
constexpr int NU = 2 * KU;
constexpr int NI = MT * 32;
constexpr int OWN = NI / P;
static_assert(NI % P == 0 && P <= S, "owners");
constexpr bool RNOOP = OPT & 1, RIL = OPT & 2, RRM = OPT & 4, REPI = (OPT & 8) && S > 1;
extern __shared__ __align__(16) float red[];
__shared__ __align__(8) uint64_t rbar;
const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, cc = lane & 3;
const int strip = blockIdx.x / S, rank = blockIdx.x % S;
const int kbs = (rank * WK + warp) * KU;
const uint32_t rbar_s = (uint32_t)__cvta_generic_to_shared(&rbar);
const uint8_t* wl = RRM ? w + ((((size_t)rank * (gridDim.x / S) + strip) * WK + warp) * NU) * 2048 + lane * 16
: w + ((size_t)(blockIdx.x * WK + warp) * NU) * 2048 + lane * 16;
uint4 wv[NU][4];
uint4 xv[KU][MT][2];
#pragma unroll
for (int n = 0; n < NU; n++) {
const uint8_t* p = wl + n * 2048;
wv[n][0] = ldw(p); wv[n][1] = ldw(p + 512); wv[n][2] = ldw(p + 1024); wv[n][3] = ldw(p + 1536);
}
#pragma unroll
for (int j = 0; j < KU; j++)
#pragma unroll
for (int i = 0; i < MT; i++) {
const __nv_bfloat16* q = x + (size_t)min(8 * i + g, m - 1) * K + (kbs + j) * 64 + cc * 16;
xv[j][i][0] = ldx(q); xv[j][i][1] = ldx(q + 8);
}
if constexpr (!RNOOP) order_point(m);
if (S > 1) {
if (rank < P && threadIdx.x == 0) {
mbar_init(rbar_s, 1);
mbar_expect_tx(rbar_s, (S - (REPI ? 0 : 1)) * OWN * 16);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
}
float acc[2][MT][4];
#pragma unroll
for (int h = 0; h < 2; h++)
#pragma unroll
for (int i = 0; i < MT; i++) acc[h][i][0] = acc[h][i][1] = acc[h][i][2] = acc[h][i][3] = 0.f;
if constexpr (RIL) {
#pragma unroll
for (int j = 0; j < KU; j++) {
const uint32_t ah[16] = {wv[2 * j][0].x, wv[2 * j][0].y, wv[2 * j][0].z, wv[2 * j][0].w, wv[2 * j][1].x, wv[2 * j][1].y,
wv[2 * j][1].z, wv[2 * j][1].w, wv[2 * j][2].x, wv[2 * j][2].y, wv[2 * j][2].z, wv[2 * j][2].w,
wv[2 * j][3].x, wv[2 * j][3].y, wv[2 * j][3].z, wv[2 * j][3].w};
const uint32_t al[16] = {wv[2 * j + 1][0].x, wv[2 * j + 1][0].y, wv[2 * j + 1][0].z, wv[2 * j + 1][0].w,
wv[2 * j + 1][1].x, wv[2 * j + 1][1].y, wv[2 * j + 1][1].z, wv[2 * j + 1][1].w,
wv[2 * j + 1][2].x, wv[2 * j + 1][2].y, wv[2 * j + 1][2].z, wv[2 * j + 1][2].w,
wv[2 * j + 1][3].x, wv[2 * j + 1][3].y, wv[2 * j + 1][3].z, wv[2 * j + 1][3].w};
#pragma unroll
for (int i = 0; i < MT; i++) {
const uint4 x0 = xv[j][i][0], x1 = xv[j][i][1];
const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
#pragma unroll
for (int st = 0; st < 4; st++) {
mma16816(acc[0][i], ah + 4 * st, xb[2 * st], xb[2 * st + 1]);
mma16816(acc[1][i], al + 4 * st, xb[2 * st], xb[2 * st + 1]);
}
}
}
} else {
#pragma unroll
for (int n = 0; n < NU; n++) {
const uint32_t a[16] = {wv[n][0].x, wv[n][0].y, wv[n][0].z, wv[n][0].w, wv[n][1].x, wv[n][1].y, wv[n][1].z, wv[n][1].w,
wv[n][2].x, wv[n][2].y, wv[n][2].z, wv[n][2].w, wv[n][3].x, wv[n][3].y, wv[n][3].z, wv[n][3].w};
#pragma unroll
for (int st = 0; st < 4; st++)
#pragma unroll
for (int i = 0; i < MT; i++) {
const uint4 x0 = xv[n >> 1][i][0], x1 = xv[n >> 1][i][1];
const uint32_t xb[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
mma16816(acc[n & 1][i], a + 4 * st, xb[2 * st], xb[2 * st + 1]);
}
}
}
float4* r4 = (float4*)red;
#pragma unroll
for (int i = 0; i < MT; i++)
r4[(warp * MT + i) * 32 + lane] = make_float4(acc[0][i][0] + acc[1][i][0], acc[0][i][1] + acc[1][i][1],
acc[0][i][2] + acc[1][i][2], acc[0][i][3] + acc[1][i][3]);
if constexpr (REPI) {
__syncthreads();
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
float4* recv = r4 + WK * NI;
if (threadIdx.x < NI) {
const int idx = threadIdx.x;
float4 v = r4[idx];
#pragma unroll
for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
const int o = idx / OWN;
uint32_t dst, bar;
const uint32_t loc = (uint32_t)__cvta_generic_to_shared(recv + rank * OWN + idx % OWN);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}
if (rank < P && threadIdx.x < OWN) {
mbar_wait_cl(rbar_s, 0);
float4 v = recv[threadIdx.x];
#pragma unroll
for (int q = 1; q < S; q++) { const float4 u = recv[q * OWN + threadIdx.x]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
const int idx = rank * OWN + threadIdx.x;
const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
}
return;
}
if (S > 1) asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
__syncthreads();
for (int idx = threadIdx.x; idx < NI; idx += WK * 32) {
float4 v = r4[idx];
#pragma unroll
for (int q = 1; q < WK; q++) { const float4 u = r4[q * NI + idx]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
const int o = idx / OWN;
if (S > 1 && rank != o) {
const int sidx = rank < o ? rank : rank - 1;
uint32_t dst, bar;
const uint32_t loc = (uint32_t)__cvta_generic_to_shared(r4 + WK * NI + sidx * OWN + idx % OWN);
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(dst) : "r"(loc), "r"(o));
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(bar) : "r"(rbar_s), "r"(o));
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
continue;
}
if (S > 1) {
mbar_wait_cl(rbar_s, 0);
#pragma unroll
for (int q = 0; q < S - 1; q++) { const float4 u = r4[WK * NI + q * OWN + idx % OWN]; v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w; }
}
const int ln = idx & 31, i = idx >> 5, tok = 8 * i + 2 * (ln & 3), row = strip * 16 + (ln >> 2);
if (tok < m) { out[(size_t)tok * N + row] = v.x; out[(size_t)tok * N + row + 8] = v.z; }
if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = v.y; out[(size_t)(tok + 1) * N + row + 8] = v.w; }
}
}
}
static int g_uk_carve = -1;
void uk_set_carve(int64_t c) { g_uk_carve = (int)c; }
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9) {
const int m = x.size(0), K = x.size(1), N = out.size(1);
const int strips = N / 16;
auto st = at::cuda::getCurrentCUDAStream();
const uint8_t* wp = (const uint8_t*)w.data_ptr();
const __nv_bfloat16* xp = (const __nv_bfloat16*)x.data_ptr();
__nv_bfloat16* op = (__nv_bfloat16*)out.data_ptr();
const uint32_t* ep = (const uint32_t*)esc.data_ptr();
const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
const int rs = (int)(base >> 8);
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)                                                               \
if ((D9 >> 6) == 0 && MT == mt && ST == stg && WK == wk && CS == cs && RT == rt && (D9 & 1) == d9 && ((D9 >> 1) & 1) == xj && \
(((D9 >> 2) & 1) ? 32 / wk : 1) == ob && ((D9 >> 3) & 3) == cp &&                                               \
(((D9 >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                               \
auto kf = rd::kern<mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc>;                                                    \
const int smem = (wk + cs - 1) * rt * mt * 32 * 16 + wk * cp * rt * 1536;                                       \
if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
if (cs == 1) { cudaLaunchConfig_t l1 = {}; l1.gridDim = dim3((unsigned)(strips / rt)); l1.blockDim = dim3(wk * 32); \
l1.dynamicSmemBytes = smem; l1.stream = st; cudaLaunchAttribute a1[2];                                          \
a1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a1[0].val.programmaticStreamSerializationAllowed = 1; \
l1.attrs = a1; l1.numAttrs = 1; if (g_uk_carve >= 0) { a1[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a1[1].val.sharedMemCarveout = (unsigned)g_uk_carve; l1.numAttrs = 2; } cudaLaunchKernelEx(&l1, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0); return; } \
cudaLaunchConfig_t lc = {};                                                                                      \
lc.gridDim = dim3((unsigned)(strips / rt * cs)); lc.blockDim = dim3(wk * 32); lc.dynamicSmemBytes = smem; lc.stream = st; \
cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
lc.attrs = at; lc.numAttrs = 1; if (g_uk_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_uk_carve; lc.numAttrs = 2; }                                                                                  \
cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0);                                            \
return;                                                                                                          \
}
#define RDL6(mt, stg, wk, cs, rt, d9, xj, ob, cp) RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, 0)
#define RDL5(mt, stg, wk, cs, rt, d9, xj, ob) RDL6(mt, stg, wk, cs, rt, d9, xj, ob, 0)
#define RDL4(mt, stg, wk, cs, rt, d9, xj) RDL5(mt, stg, wk, cs, rt, d9, xj, 1)
#define RDLC(mt, stg, wk, cs, cp) RDL6(mt, stg, wk, cs, 1, 1, 0, 1, cp)
#define RDLO(mt, stg, wk, cs) RDL5(mt, stg, wk, cs, 1, 1, 0, 32 / wk)
#define RDK(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, 0, kuc)
#define RDKO(mt, stg, wk, cs, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 32 / wk, 0, kuc)
#define RDKC(mt, stg, wk, cs, cp, kuc) RDL7(mt, stg, wk, cs, 1, 1, 0, 1, cp, kuc)
#define RDX(mt, stg, wk, cs, kuc, code)                                                                              \
if (MT == mt && ST == stg && WK == wk && CS == cs && RT == 1 && D9 == (code) &&                                    \
((((code) >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                           \
constexpr int wr_ = rd::code_wr(code), cp_ = rd::code_cp(code), opt_ = rd::code_opt(code);                       \
auto kf = rd::kern<mt, stg, wk, cs, 1, (code) & 1, rd::code_xj(code), rd::code_ob(code, wk), cp_, kuc, opt_, wr_>; \
const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0); \
TORCH_CHECK(!(opt_ & (2048 | 16384)) || (rs > 0 && rs % 16 == 0 && KB / (cs * wk) <= 16), "rd F11 / ED: record block / units"); \
TORCH_CHECK(strips % wr_ == 0, "rd: strips % WR");                                                               \
if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \
if (cs == 1) { if (g_uk_carve < 0) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } cudaLaunchConfig_t l0 = {}; l0.gridDim = dim3((unsigned)(strips / wr_)); l0.blockDim = dim3(wk * wr_ * 32); l0.dynamicSmemBytes = smem; l0.stream = st; cudaLaunchAttribute a0[1]; a0[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a0[0].val.sharedMemCarveout = (unsigned)g_uk_carve; l0.attrs = a0; l0.numAttrs = 1; cudaLaunchKernelEx(&l0, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } \
cudaLaunchConfig_t lc = {};                                                                                      \
lc.gridDim = dim3((unsigned)(strips / wr_ * cs)); lc.blockDim = dim3(wk * wr_ * 32); lc.dynamicSmemBytes = smem; \
lc.stream = st;                                                                                                  \
cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;                                       \
at[0].val.clusterDim.x = cs; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                            \
lc.attrs = at; lc.numAttrs = 1; if (g_uk_carve >= 0) { at[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[1].val.sharedMemCarveout = (unsigned)g_uk_carve; lc.numAttrs = 2; }                                                                                  \
cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs);                                           \
return;                                                                                                          \
}
#ifdef RD_SMALLM
RDX(1, 1, 4, 4, 8, 549) RDX(1, 1, 16, 1, 8, 101) RDX(1, 2, 4, 4, 8, 49185) RDX(1, 2, 8, 1, 2, 101)
RDX(1, 2, 8, 1, 2, 229) RDX(1, 2, 8, 1, 2, 4197) RDX(1, 2, 8, 1, 2, 5351) RDX(1, 2, 16, 2, 2, 97)
RDX(1, 2, 16, 2, 2, 289) RDX(1, 2, 16, 2, 2, 353) RDX(2, 1, 4, 1, 4, 1059) RDX(2, 1, 4, 1, 4, 1123)
RDX(2, 1, 4, 1, 4, 1571) RDX(2, 1, 4, 4, 8, 49187) RDX(2, 1, 4, 4, 8, 50211) RDX(2, 1, 4, 4, 8, 50275)
RDX(2, 1, 8, 2, 8, 25635) RDX(4, 1, 4, 1, 4, 1059) RDX(4, 1, 4, 1, 4, 32803) RDX(4, 1, 4, 1, 4, 33827)
RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 4, 2, 101) RDX(1, 1, 16, 1, 8, 229) RDX(2, 2, 8, 1, 16, 113) RDX(2, 2, 4, 1, 16, 113)
RDX(2, 2, 4, 1, 16, 2097)
RDX(2, 1, 4, 1, 4, 131683) RDX(2, 1, 4, 1, 4, 133731) RDX(2, 1, 4, 1, 4, 918051) RDX(2, 1, 4, 1, 4, 920099)
RDX(1, 2, 16, 1, 8, 1127) RDX(1, 2, 16, 1, 8, 103) RDX(2, 2, 4, 4, 8, 50275) RDX(2, 2, 4, 4, 8, 1123)
RDX(2, 2, 8, 1, 16, 121) RDX(2, 2, 4, 1, 16, 121)
RDX(1, 2, 16, 1, 8, 1049703) RDX(2, 1, 4, 4, 8, 1098851) RDX(2, 2, 4, 4, 8, 1098851)
RDX(1, 4, 8, 1, 16, 1059) RDX(2, 4, 4, 1, 4, 33)
#endif
#ifdef RD_KUC_MORE
RDX(1, 1, 4, 1, 4, 37) RDX(1, 1, 4, 4, 4, 37) RDX(1, 1, 4, 4, 8, 37) RDX(1, 1, 4, 4, 8, 101)
RDX(1, 1, 4, 4, 8, 293) RDX(1, 1, 16, 1, 1, 101) RDX(1, 1, 16, 1, 8, 37) RDX(1, 2, 4, 4, 4, 101)
RDX(1, 2, 4, 4, 8, 49249) RDX(1, 2, 4, 4, 8, 49441) RDX(1, 2, 4, 4, 8, 50211) RDX(1, 2, 8, 1, 2, 37)
RDX(1, 2, 8, 1, 2, 1127) RDX(1, 2, 8, 1, 2, 2149) RDX(1, 2, 8, 1, 2, 4133) RDX(1, 2, 8, 1, 2, 41057)
RDX(1, 2, 8, 4, 2, 33) RDX(1, 2, 8, 4, 2, 37) RDX(1, 2, 8, 4, 2, 101) RDX(1, 2, 8, 4, 2, 357)
RDX(1, 2, 16, 1, 4, 97) RDX(1, 2, 16, 2, 2, 33) RDX(2, 1, 4, 1, 4, 545) RDX(2, 1, 4, 1, 4, 547)
RDX(2, 1, 4, 1, 4, 1635) RDX(2, 1, 4, 1, 4, 2595) RDX(2, 1, 4, 1, 4, 3619) RDX(2, 1, 4, 4, 8, 42531)
RDX(2, 1, 4, 4, 8, 49185) RDX(2, 1, 4, 4, 8, 50467) RDX(2, 1, 4, 4, 8, 50531) RDX(2, 1, 4, 4, 8, 50723)
RDX(2, 1, 8, 1, 2, 1571) RDX(2, 2, 4, 1, 4, 49) RDX(2, 2, 4, 1, 4, 1059) RDX(2, 2, 4, 1, 4, 3107)
RDX(2, 2, 4, 1, 4, 33827) RDX(2, 2, 4, 4, 8, 33) RDX(2, 2, 4, 4, 8, 33827) RDX(2, 2, 4, 4, 8, 42019)
RDX(2, 2, 4, 4, 8, 50227) RDX(2, 2, 8, 1, 2, 49) RDX(2, 2, 8, 1, 2, 1123) RDX(2, 2, 8, 1, 2, 32865)
RDX(4, 1, 4, 1, 4, 1123) RDX(4, 1, 4, 1, 4, 1571) RDX(4, 1, 8, 1, 2, 1059) RDX(4, 2, 8, 1, 2, 33)
RDX(4, 2, 8, 1, 2, 1123)
#endif
#ifdef RD_XLIST
RD_XLIST
#endif
TORCH_CHECK(false, "rd: no instantiation MT=", MT, " ST=", ST, " WK=", WK, " CS=", CS, " RT=", RT, " D9=", D9);
}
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
DEV uint32_t mbar_test(uint32_t bar, uint32_t phase) {
uint32_t r;
asm volatile("{ .reg .pred P; mbarrier.test_wait.parity.shared::cta.b64 P, [%1], %2; selp.u32 %0, 1, 0, P; }" : "=r"(r) : "r"(bar), "r"(phase) : "memory");
return r;
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
:: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV float4 lds128f(uint32_t a) { float4 v; asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "r"(a)); return v; }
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
DEV uint32_t mapa(uint32_t a, uint32_t rank) {
uint32_t r;
asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
return r;
}
DEV void st_async4(uint32_t dst, float a, float b, float c, float d, uint32_t bar) {
asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
:: "r"(dst), "f"(a), "f"(b), "f"(c), "f"(d), "r"(bar) : "memory");
}
DEV void wgmma128(float* d, const uint32_t* a, uint64_t db) {
asm volatile("{\n"
"wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, {%64, %65, %66, %67}, %68, 1, 1, 1, 0;\n}\n"
: "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
: "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "l"(db));
}
constexpr int NCW = 8, WB = NCW * 1536, XT = 128 * 128, HALF = 16384;
struct Params {
const uint8_t* w;
const uint32_t* esc;
long long* dbg;
int m, N, KB, RT;
uint32_t base4, xtb;
int kb[16];
__nv_bfloat16* out;
int nsub;
const __nv_bfloat16* x;
int K;
float* stg;
unsigned* tick;
unsigned* flg;
};
template <int WS, int XS, int CH = 1, bool NORECV = false, int RB = 2 * 16384>
struct Geo {
static constexpr int XR = XS * XT * CH, WR = WS * WB * CH;
static constexpr int RECS = NCW * 176;
static constexpr int RECV = NORECV ? 0 : RB;
static constexpr int OFF_W = XR, OFF_RECV = XR + WR, OFF_REC = OFF_RECV + RECV, OFF_BAR = OFF_REC + RECS;
static constexpr int NBAR = 2 * XS + 2 * WS + 1 + 16 + 1;
static constexpr int OFF_EPW = OFF_BAR + NBAR * 8;
static constexpr int SMEM = 1024 + OFF_EPW + 16;
static_assert(OFF_RECV % 1024 == 0, "receive / store tiles need 1024 B alignment (128B swizzle)");
static_assert(SMEM <= 232448, "shared memory");
};
constexpr int THREADS = 384, RCONS = 240;
template <int WS, int XS, int S, int ABL>
__global__ void __launch_bounds__(THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ Params p, const __grid_constant__ CUtensorMap omap,
const __grid_constant__ CUtensorMap xmap2) {
constexpr int CH = (ABL & 262144) ? 2 : 1;
constexpr bool NORECV = (ABL & 16) && (ABL & 131072);
using GG = Geo<WS, XS, CH, NORECV, S == 4 ? 16384 : 32768>;
constexpr bool WATCH = ABL & 1048576;
constexpr bool XPF = ABL & 4096;
constexpr bool STAG = ABL & 8388608;
constexpr bool PR = (ABL & 1073741824) && (ABL & 131072);
constexpr int DBGW = WATCH ? 160 : 16;
static_assert(S == 1 || S == 2 || S == 4, "wqx: S = 1, 2 or 4");
static_assert(S != 4 || ((ABL & 131072) && !(ABL & (1048576 | 536870912 | 1073741824 | 65536 | 16777216))),
"S = 4 needs ST and no WATCH / XM / PR / DS / DSW (the epoch helper uses warp 10)");
constexpr bool NOW = ABL & 32;
extern __shared__ __align__(1024) unsigned char smem_raw[];
unsigned char* smem = smem_raw + ((1024u - (s2u(smem_raw) & 1023u)) & 1023u);
const uint32_t sb = s2u(smem);
const uint32_t xring = sb, wring = sb + GG::OFF_W, recv = sb + GG::OFF_RECV, recs = sb + GG::OFF_REC;
uint64_t* xfull = (uint64_t*)(smem + GG::OFF_BAR);
uint64_t* xempty = xfull + XS;
uint64_t* wfull = xempty + XS;
uint64_t* wempty = wfull + WS;
uint64_t* recbar = wempty + WS;
uint64_t* rbar = recbar + 1;
uint64_t* epbar = rbar + 16;
uint32_t* epw = (uint32_t*)(smem + GG::OFF_EPW);
const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
const int b = blockIdx.x, rt = b / S, ks = b % S;
const int kb0 = p.kb[ks], KBc = p.kb[ks + 1] - kb0;
#define WQX_TS(k) if (p.dbg) { long long t_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory"); p.dbg[b * DBGW + (k)] = t_; }
if (tid == 0) {
WQX_TS(0)
if (p.dbg) { uint32_t sm_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); p.dbg[b * DBGW + 5] = sm_; }
}
constexpr bool XM = ABL & 536870912;
static_assert(!(XM && WATCH), "XM uses the watcher warps");
const bool wprod = warp == NCW && lane == 0, xprod = warp == NCW + 1 && lane == 0;
const int xi = warp - (NCW + 1);
const int NCH = KBc / CH;
const size_t wstride = (size_t)p.RT * S * WB * CH;
const uint8_t* wsrc = p.w + (size_t)(rt * S + ks) * WB * CH;
uint64_t pol = 0;
auto wload = [&](const int c) {
const int slot = c % WS;
mbar_expect_tx(s2u(&wfull[slot]), (ABL & 8) ? 0 : WB * CH);
if (!(ABL & 8)) bulk_g2s_ef(wring + slot * WB * CH, wsrc + (size_t)c * wstride, WB * CH, s2u(&wfull[slot]), pol);
};
auto xload = [&](const int c) {
const int slot = c % XS;
const uint32_t bar = s2u(&xfull[slot]);
if (ABL & 2) { mbar_arrive(bar); return; }
if constexpr (XM) {
mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
for (int sb = 0; sb < 4 * CH; sb++)
if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
return;
}
mbar_expect_tx(bar, p.xtb * CH);
#pragma unroll
for (int u = 0; u < CH; u++) tma_2d(xring + (slot * CH + u) * XT, &xmap, (kb0 + c * CH + u) * 64, 0, bar);
};
auto xload_part = [&](const int c, const int who) {
const int slot = c % XS;
const uint32_t bar = s2u(&xfull[slot]);
if (who == 0) mbar_expect_tx(bar, (uint32_t)(p.nsub * 4096 * CH));
#pragma unroll 1
for (int sb = who; sb < 4 * CH; sb += 3)
if (sb % 4 < p.nsub) tma_2d(xring + (slot * CH + sb / 4) * XT + (sb % 4) * 4096, &xmap2, (kb0 + c * CH + sb / 4) * 64, 32 * (sb % 4), bar);
};
if (wprod) {
for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW); }
mbar_init(s2u(recbar), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
if constexpr (XPF) {
for (int r = b; r < p.m; r += (int)gridDim.x)
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.x + (size_t)r * p.K), "r"((uint32_t)(p.K * 2)) : "memory");
}
mbar_expect_tx(s2u(recbar), GG::RECS);
bulk_g2s(recs, (const uint8_t*)(p.esc + (size_t)(rt * S + ks) * NCW * 44), GG::RECS, s2u(recbar));
if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < NCH; c++) wload(c);
}
if (xprod) {
for (int i = 0; i < XS; i++) { mbar_init(s2u(&xfull[i]), 1); mbar_init(s2u(&xempty[i]), 2); }
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap) : "memory");
asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&omap) : "memory");
if (XM) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmap2) : "memory");
if (!NOW) for (int c = 0; c < XS && c < NCH; c++) xload(c);
}
if (tid == 0) {
for (int i = 0; i < 2; i++) {
if constexpr (PR) {
for (int k = 0; k < 8; k++) {
mbar_init(s2u(&rbar[8 * i + k]), 1);
mbar_expect_tx(s2u(&rbar[8 * i + k]), (S == 2 && !(ABL & 16)) ? HALF / 8 : 0);
}
} else {
mbar_init(s2u(&rbar[8 * i]), 1);
mbar_expect_tx(s2u(&rbar[8 * i]), (S >= 2 && !(ABL & 16)) ? (S == 4 ? HALF / 2 : HALF) : 0);
}
}
if (S == 4) mbar_init(s2u(epbar), 1);
asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
if (S >= 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
if (warp >= NCW) {
asm volatile("setmaxnreg.dec.sync.aligned.u32 24;" ::: "memory");
if (S == 4 && warp == NCW + 2 && lane == 0 && !(ABL & 16)) {
const unsigned ep = atomicAdd(p.tick + b, 1u) + 1u;
asm volatile("st.shared.u32 [%0], %1;" :: "r"(s2u(epw)), "r"(ep) : "memory");
asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" :: "r"(s2u(epbar)) : "memory");
}
if (!NOW) {
if (wprod) {
if constexpr (STAG) {
mbar_wait(s2u(&wfull[0]), 0);
for (int c = 1; c < WS && c < NCH; c++) wload(c);
}
for (int c = WS; c < NCH; c++) {
mbar_wait(s2u(&wempty[c % WS]), ((c / WS) - 1) & 1);
wload(c);
}
} else if (XM && lane == 0 && xi >= 0 && xi < 3 && !(ABL & 2)) {
for (int c = XS; c < NCH; c++) {
mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
xload_part(c, xi);
}
} else if (xprod) {
for (int c = XS; c < NCH; c++) {
mbar_wait(s2u(&xempty[c % XS]), ((c / XS) - 1) & 1);
xload(c);
}
} else if (WATCH && p.dbg && lane == 0 && (warp == NCW + 2 || warp == NCW + 3)) {
const bool wx = warp == NCW + 2;
for (int c = 0; c < NCH && c < 64; c++) {
const int n_ = wx ? WS : XS;
mbar_wait(s2u(wx ? &wfull[c % n_] : &xfull[c % n_]), (uint32_t)((c / n_) & 1));
long long t_;
asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t_) :: "memory");
p.dbg[b * DBGW + (wx ? 16 : 80) + c] = t_;
}
}
}
return;
}
asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(RCONS) : "memory");
const int h = warp >> 2, w4 = warp & 3, t = tid & 127;
static_assert(!(ABL & 8192), "IL was dropped (slower on H100 / H200); bit 4096 is now XPF");
float acc[64];
#pragma unroll
for (int i = 0; i < 64; i++) acc[i] = 0.f;
const uint32_t wrecs = recs + warp * 176;
uint32_t myrec = 0xFFFFFFFFu, em0 = 0, em1 = 0;
uint32_t nxrec = 0xFFFFFFFFu;
uint32_t A0[16], A1[16];
uint4 wr[3];
constexpr bool LF = ABL & 134217728;
constexpr bool RQ = (ABL & 268435456) && false;
uint4 wq2[LF ? 2 : 1][3];
uint32_t q0 = 0xFFFFFFFFu, q1 = 0xFFFFFFFFu, q2 = 0xFFFFFFFFu, q3 = 0xFFFFFFFFu;
const uint32_t b4 = p.base4;
const uint32_t wlane = wring + warp * 1536 + lane * 16;
struct Ring { uint32_t s, ph; };
auto adv = [](Ring& r, const uint32_t n) { if (++r.s == n) { r.s = 0; r.ph ^= 1u; } };
auto lds_unit = [&](const uint32_t slot, const int sub, const int j) {
if constexpr (ABL & 4) { wr[0] = make_uint4(j, lane, 3, 4); wr[1] = make_uint4(5, j, 7, 8); wr[2] = make_uint4(9, 10, j, 12); }
else { const uint32_t ua = wlane + (slot * CH + sub) * WB; wr[0] = lds128(ua); wr[1] = lds128(ua + 512); wr[2] = lds128(ua + 1024); }
};
auto lds_into = [&](uint4 (&w)[3], const uint32_t slot, const int sub, const int j) {
if constexpr (ABL & 4) { w[0] = make_uint4(j, lane, 3, 4); w[1] = make_uint4(5, j, 7, 8); w[2] = make_uint4(9, 10, j, 12); }
else { const uint32_t ua = wlane + (slot * CH + sub) * WB; w[0] = lds128(ua); w[1] = lds128(ua + 512); w[2] = lds128(ua + 1024); }
};
auto decw = [&](uint32_t (&Ab)[16], const uint4 (&w)[3]) {
#pragma unroll
for (int s_ = 0; s_ < 4; s_++) {
const uint32_t lg = s_ == 0 ? w[0].x : s_ == 1 ? w[0].y : s_ == 2 ? w[0].z : w[0].w;
const uint32_t lg8 = s_ == 0 ? w[1].x : s_ == 1 ? w[1].y : s_ == 2 ? w[1].z : w[1].w;
const uint32_t cw = s_ == 0 ? w[2].x : s_ == 1 ? w[2].y : s_ == 2 ? w[2].z : w[2].w;
if constexpr (ABL & 64) {
asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 0]) : "r"(lg));
asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 1]) : "r"(lg8));
asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 2]) : "r"(cw));
asm volatile("mov.b32 %0, %1;" : "=r"(Ab[4 * s_ + 3]) : "r"(lg ^ cw));
} else {
HG2(cw, b4, hg, hg8)
Ab[4 * s_ + 0] = prmt(lg, hg, 0x5140);
Ab[4 * s_ + 1] = prmt(lg8, hg8, 0x5140);
Ab[4 * s_ + 2] = prmt(lg, hg, 0x7362);
Ab[4 * s_ + 3] = prmt(lg8, hg8, 0x7362);
}
}
};
auto dec = [&](uint32_t (&Ab)[16]) { decw(Ab, wr); };
constexpr bool EV = ABL & 2097152;
constexpr bool EQ = ABL & 4194304;
constexpr bool EC = ABL & 33554432;
auto patch = [&](const int j, uint32_t (&Ab)[16]) {
if constexpr (RQ && !(ABL & 256)) {
const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
if ((em & 1u) && (q0 & 0xFFu) == (uint32_t)j) {
uint32_t more;
do {
const int e = (q0 >> 13) & 31;
const uint32_t hb = (q0 >> 18) & 0xFFu;
const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
#pragma unroll
for (int r = 0; r < 16; r++)
if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
more = (q0 >> 8) & 1u;
q0 = q1; q1 = q2; q2 = q3;
const uint32_t nx = q2 >> 26;
q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
} while (more);
}
return;
}
if constexpr (EC && !(ABL & 256)) {
if (!__any_sync(0xffffffffu, (myrec & 0xFFu) == (uint32_t)j)) return;
bool hit = (myrec & 0xFFu) == (uint32_t)j;
while (true) {
const uint32_t e = (myrec >> 13) & 31u;
const uint32_t sel = hit ? (e >> 1) : 99u;
const uint32_t hb = (myrec >> 18) & 0xFFu;
const uint32_t msk = (e & 1u) ? 0x00FFFFFFu : 0xFFFF00FFu;
const uint32_t val = (e & 1u) ? (hb << 24) : (hb << 8);
#define WQX_PU(r) asm("{ .reg .pred q; setp.eq.u32 q, %1, " #r "; @q lop3.b32 %0, %0, %2, %3, 0xEA; }" : "+r"(Ab[r]) : "r"(sel), "r"(msk), "r"(val));
WQX_PU(0) WQX_PU(1) WQX_PU(2) WQX_PU(3) WQX_PU(4) WQX_PU(5) WQX_PU(6) WQX_PU(7)
WQX_PU(8) WQX_PU(9) WQX_PU(10) WQX_PU(11) WQX_PU(12) WQX_PU(13) WQX_PU(14) WQX_PU(15)
#undef WQX_PU
const bool more = hit && ((myrec >> 8) & 1u);
if (hit) {
const uint32_t nx = myrec >> 26;
myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
}
if (!__any_sync(0xffffffffu, more)) break;
hit = more;
}
return;
}
if constexpr (!(ABL & 256)) {
bool hit;
if constexpr (EV) {
hit = __any_sync(0xffffffffu, em0 & 1u);
em0 = (em0 >> 1) | (em1 << 31); em1 >>= 1;
if (!hit) return;
hit = (myrec & 0xFFu) == (uint32_t)j;
} else {
const uint32_t em = j < 32 ? (em0 >> j) : (em1 >> (j - 32));
hit = (em & 1u) && (myrec & 0xFFu) == (uint32_t)j;
}
if (hit) {
uint32_t more;
do {
const int e = (myrec >> 13) & 31;
const uint32_t hb = (myrec >> 18) & 0xFFu;
const uint32_t msk = (e & 1) ? 0x00FFFFFFu : 0xFFFF00FFu;
const uint32_t val = (e & 1) ? (hb << 24) : (hb << 8);
if constexpr (ABL & 524288) {
const uint32_t ri = (uint32_t)(e >> 1);
asm volatile("{\n"
"T%=: .branchtargets L0%=, L1%=, L2%=, L3%=, L4%=, L5%=, L6%=, L7%=, L8%=, L9%=, L10%=, L11%=, L12%=, L13%=, L14%=, L15%=;\n"
"brx.idx %16, T%=;\n"
"L0%=: lop3.b32 %0, %0, %17, %18, 0xEA; bra.uni E%=;\n"
"L1%=: lop3.b32 %1, %1, %17, %18, 0xEA; bra.uni E%=;\n"
"L2%=: lop3.b32 %2, %2, %17, %18, 0xEA; bra.uni E%=;\n"
"L3%=: lop3.b32 %3, %3, %17, %18, 0xEA; bra.uni E%=;\n"
"L4%=: lop3.b32 %4, %4, %17, %18, 0xEA; bra.uni E%=;\n"
"L5%=: lop3.b32 %5, %5, %17, %18, 0xEA; bra.uni E%=;\n"
"L6%=: lop3.b32 %6, %6, %17, %18, 0xEA; bra.uni E%=;\n"
"L7%=: lop3.b32 %7, %7, %17, %18, 0xEA; bra.uni E%=;\n"
"L8%=: lop3.b32 %8, %8, %17, %18, 0xEA; bra.uni E%=;\n"
"L9%=: lop3.b32 %9, %9, %17, %18, 0xEA; bra.uni E%=;\n"
"L10%=: lop3.b32 %10, %10, %17, %18, 0xEA; bra.uni E%=;\n"
"L11%=: lop3.b32 %11, %11, %17, %18, 0xEA; bra.uni E%=;\n"
"L12%=: lop3.b32 %12, %12, %17, %18, 0xEA; bra.uni E%=;\n"
"L13%=: lop3.b32 %13, %13, %17, %18, 0xEA; bra.uni E%=;\n"
"L14%=: lop3.b32 %14, %14, %17, %18, 0xEA; bra.uni E%=;\n"
"L15%=: lop3.b32 %15, %15, %17, %18, 0xEA;\n"
"E%=:\n}\n"
: "+r"(Ab[0]), "+r"(Ab[1]), "+r"(Ab[2]), "+r"(Ab[3]), "+r"(Ab[4]), "+r"(Ab[5]), "+r"(Ab[6]), "+r"(Ab[7]),
"+r"(Ab[8]), "+r"(Ab[9]), "+r"(Ab[10]), "+r"(Ab[11]), "+r"(Ab[12]), "+r"(Ab[13]), "+r"(Ab[14]), "+r"(Ab[15])
: "r"(ri), "r"(msk), "r"(val));
} else {
#pragma unroll
for (int r = 0; r < 16; r++)
if ((e >> 1) == r) Ab[r] = (Ab[r] & msk) | val;
}
more = (myrec >> 8) & 1u;
if constexpr (EQ) {
myrec = nxrec;
const uint32_t nx = myrec >> 26;
nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
} else {
const uint32_t nx = myrec >> 26;
myrec = nx < 32 ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
}
} while (more);
}
}
};
constexpr bool NF = ABL & 16384;
constexpr bool EP = (!(ABL & 2048) && !NOW && !NF) || ((ABL & 32768) && NOW);
Ring xc = {0, 0};
Ring xr = {0, 0};
Ring wrl = {0, 0};
Ring wl = {0, 0};
uint32_t xok = 0, wok = 0;
auto step = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par) {
const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
wg_fence();
if constexpr (EP) {
if (cfirst) {
Ring x = xc;
adv(x, XS);
xok = mbar_test(s2u(&xfull[x.s]), x.ph);
wok = mbar_test(s2u(&wfull[wl.s]), wl.ph);
if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
}
}
{
const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
if constexpr (!(ABL & 1)) {
wgmma128(acc, Ac + 0, d0 + 0);
wgmma128(acc, Ac + 4, d0 + 2);
wgmma128(acc, Ac + 8, d0 + 4);
wgmma128(acc, Ac + 12, d0 + 6);
} else {
asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
}
}
wg_commit();
wg_wait<1>();
if (clast) adv(xc, XS);
if (cfirst && j > 0) {
if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
adv(xr, XS);
}
dec(An);
if (j + 1 < KBc) {
patch(j + 1, An);
if (cfirst) {
if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
adv(wrl, WS);
}
if (j + 2 < KBc) {
if (cfirst && !NOW && !NF && !(EP && wok)) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
lds_unit(wl.s, par, j + 2);
if (clast) adv(wl, WS);
}
}
};
auto stepLF = [&](const int j, uint32_t (&Ac)[16], uint32_t (&An)[16], const int par, const int sp, const bool late) {
const bool cfirst = CH == 1 || par == 0, clast = CH == 1 || par == CH - 1;
if (cfirst && !NOW && !NF && !xok) mbar_wait(s2u(&xfull[xc.s]), xc.ph);
const uint32_t wok_now = wok;
if (!late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
wg_fence();
if constexpr (EP) {
if (cfirst) {
Ring x = xc, w = wl;
adv(x, XS); adv(w, WS);
xok = mbar_test(s2u(&xfull[x.s]), x.ph);
wok = mbar_test(s2u(&wfull[w.s]), w.ph);
if constexpr (NOW) asm volatile("" :: "r"(xok), "r"(wok));
}
}
{
const uint64_t d0 = make_desc(xring + (xc.s * CH + par) * XT);
if constexpr (!(ABL & 1)) {
wgmma128(acc, Ac + 0, d0 + 0);
wgmma128(acc, Ac + 4, d0 + 2);
wgmma128(acc, Ac + 8, d0 + 4);
wgmma128(acc, Ac + 12, d0 + 6);
} else {
asm volatile("" :: "r"(Ac[0]), "r"(Ac[1]), "r"(Ac[2]), "r"(Ac[3]), "r"(Ac[4]), "r"(Ac[5]), "r"(Ac[6]), "r"(Ac[7]));
asm volatile("" :: "r"(Ac[8]), "r"(Ac[9]), "r"(Ac[10]), "r"(Ac[11]), "r"(Ac[12]), "r"(Ac[13]), "r"(Ac[14]), "r"(Ac[15]));
}
}
wg_commit();
if (late && cfirst && j + 2 < KBc && !NOW && !NF && !wok_now) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
lds_into(wq2[sp], wl.s, par, j + 2);
if (clast) adv(wl, WS);
wg_wait<1>();
if (clast) adv(xc, XS);
if (cfirst && j > 0) {
if (!NOW && t == 0) mbar_arrive(s2u(&xempty[xr.s]));
adv(xr, XS);
}
decw(An, wq2[1 - sp]);
if (j + 1 < KBc) {
patch(j + 1, An);
if (cfirst) {
if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
adv(wrl, WS);
}
}
};
if (LF && KBc > 0) {
if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
lds_into(wq2[0], wl.s, 0, 0);
if constexpr (CH == 1) adv(wl, WS);
mbar_wait(s2u(recbar), 0);
const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
if constexpr (RQ) {
q0 = myrec;
uint32_t nx = q0 >> 26; q1 = (q0 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
nx = q1 >> 26; q2 = (q1 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
nx = q2 >> 26; q3 = (q2 != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu;
}
em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; q0 = q1 = q2 = q3 = 0xFFFFFFFFu; em0 = 0; em1 = 0; }
decw(A0, wq2[0]);
patch(0, A0);
if constexpr (CH == 1) {
if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
adv(wrl, WS);
}
if (KBc > 1) {
if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
lds_into(wq2[1], wl.s, 1 % CH, 1);
adv(wl, WS);
}
} else if (KBc > 0) {
if (!NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
lds_unit(wl.s, 0, 0);
if constexpr (CH == 1) adv(wl, WS);
mbar_wait(s2u(recbar), 0);
const uint32_t f = (lds32(wrecs + 128 + (lane >> 2) * 4) >> ((lane & 3) * 8)) & 0xFFu;
myrec = f < 32 ? lds32(wrecs + f * 4) : 0xFFFFFFFFu;
if constexpr (EQ) { const uint32_t nx = myrec >> 26; nxrec = (myrec != 0xFFFFFFFFu && nx < 32) ? lds32(wrecs + nx * 4) : 0xFFFFFFFFu; }
em0 = lds32(wrecs + 160); em1 = lds32(wrecs + 164);
if constexpr (ABL & 67108864) { myrec = 0xFFFFFFFFu; nxrec = 0xFFFFFFFFu; em0 = 0; em1 = 0; }
dec(A0);
patch(0, A0);
if constexpr (CH == 1) {
if constexpr (!NOW) { __syncwarp(); if (lane == 0) mbar_arrive(s2u(&wempty[wrl.s])); }
adv(wrl, WS);
}
if (KBc > 1) {
if (CH == 1 && !NOW) mbar_wait(s2u(&wfull[wl.s]), wl.ph);
lds_unit(wl.s, 1 % CH, 1);
adv(wl, WS);
}
}
if (tid == 0) WQX_TS(1)
long long lc0 = 0;
if (tid == 0 && p.dbg) asm volatile("mov.u64 %0, %%clock64;" : "=l"(lc0) :: "memory");
if constexpr (LF) {
stepLF(0, A0, A1, 0, 0, true);
stepLF(1, A1, A0, 1 % CH, 1, true);
}
#pragma unroll 1
for (int j0 = LF ? 2 : 0; j0 < KBc; j0 += 2) {
if constexpr (LF) {
stepLF(j0, A0, A1, 0, 0, false);
stepLF(j0 + 1, A1, A0, 1 % CH, 1, false);
} else {
step(j0, A0, A1, 0);
step(j0 + 1, A1, A0, 1 % CH);
}
}
wg_wait<0>();
#pragma unroll
for (int i = 0; i < 64; i++) asm volatile("" : "+f"(acc[i]) :: "memory");
if (tid == 0) WQX_TS(2)
if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + 15] = c_ - lc0; }
if (tid == 128) WQX_TS(7)
#ifdef WQX_ECLK
long long ec0, ecl;
asm volatile("mov.u64 %0, %%clock64;" : "=l"(ec0) :: "memory");
ecl = ec0;
#define ECK(k) if (tid == 0 && p.dbg) { long long c_; asm volatile("mov.u64 %0, %%clock64;" : "=l"(c_) :: "memory"); p.dbg[b * DBGW + (k)] = c_ - ecl; ecl = c_; }
#else
#define ECK(k)
#endif
const uint32_t myrecv = recv + (uint32_t)(h * (GG::RECV / 2));
constexpr bool DS = ABL & 65536;
constexpr bool STM = ABL & 131072;
constexpr bool DSW = STM && (ABL & 16777216);
static_assert(!STM || WS >= 2, "ST needs 2 W slots");
auto stm_tile = [&]() -> uint32_t {
const int jt = NCH - WS + (CH == 1 ? h : 0);
const uint32_t tslot = (uint32_t)(jt % WS);
if (!NOW) mbar_wait(s2u(&wempty[tslot]), (uint32_t)((jt / WS) & 1));
return wring + tslot * WB * CH + (CH == 1 ? 0u : (uint32_t)(h * 8192));
};
auto stm_pair = [&](const float* v, const uint32_t tile, const int k) {
const int q = lane >> 3, r_ = lane & 7;
const __nv_bfloat162 m0 = __floats2bfloat162_rn(v[0], v[1]), m1 = __floats2bfloat162_rn(v[2], v[3]);
const __nv_bfloat162 m2 = __floats2bfloat162_rn(v[4], v[5]), m3 = __floats2bfloat162_rn(v[6], v[7]);
const int tok = 8 * (2 * k + (q >> 1)) + r_, chunk = 2 * w4 + (q & 1);
const uint32_t a = tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4));
asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};"
:: "r"(a), "r"(*(const uint32_t*)&m0), "r"(*(const uint32_t*)&m1), "r"(*(const uint32_t*)&m2),
"r"(*(const uint32_t*)&m3) : "memory");
};
auto stm_finish = [&](const int hf, const uint32_t tile) {
if constexpr (DSW) {
__syncwarp();
ECK(12)
#pragma unroll
for (int i = 0; i < 4; i++) {
const int tok = 16 * i + (lane >> 1), chunk = 2 * w4 + (lane & 1);
const uint4 v = lds128(tile + (uint32_t)(tok * 128 + ((chunk ^ (tok & 7)) << 4)));
const int gt = 64 * hf + tok;
if (gt < p.m) {
uint4* o = (uint4*)(p.out + (size_t)gt * p.N + rt * 128 + 64 * h + chunk * 8);
asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(o), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
}
} else {
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
ECK(12)
if (t == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
}
};
auto store_stm = [&](const int hf) {
const uint32_t tile = stm_tile();
#pragma unroll
for (int k = 0; k < 4; k++) stm_pair(acc + 32 * hf + 8 * k, tile, k);
stm_finish(hf, tile);
};
auto store_half = [&](const int hf, const uint32_t tile) {
const int g = lane >> 2, cc = lane & 3;
const bool odd = g & 1;
const int rp = 8 * w4 + (g >> 1);
#pragma unroll
for (int i = 0; i < 8; i++) {
const float* v = acc + 32 * hf + 4 * i;
const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
if constexpr (DS) {
const int tok = 64 * hf + tk;
if (tok < p.m) {
uint32_t* o = (uint32_t*)(p.out + (size_t)tok * p.N + rt * 128 + 64 * h) + rp;
asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
}
} else {
const uint32_t row = tile + (uint32_t)(tk * 128);
const uint32_t a0 = row + (uint32_t)((((rp >> 2) ^ (tk & 7)) << 4) + ((rp & 3) << 2));
const uint32_t a1 = row + (uint32_t)(((((rp + 4) >> 2) ^ (tk & 7)) << 4) + (((rp + 4) & 3) << 2));
asm volatile("st.shared.u32 [%0], %1;" :: "r"(a0), "r"(*(const uint32_t*)&lo) : "memory");
asm volatile("st.shared.u32 [%0], %1;" :: "r"(a1), "r"(*(const uint32_t*)&hi) : "memory");
}
}
if constexpr (!DS) {
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
ECK(12)
if (t == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(64 * hf), "r"(tile) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
} else {
ECK(12)
}
};
auto recv_pipe = [&](auto hfc) {
constexpr int HF = decltype(hfc)::value;
const uint32_t tile = stm_tile();
#pragma unroll
for (int k = 0; k < 8; k++) {
mbar_wait_cl(s2u(&rbar[8 * h + k]), 0);
const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
acc[32 * HF + 4 * k] += r.x; acc[32 * HF + 4 * k + 1] += r.y; acc[32 * HF + 4 * k + 2] += r.z; acc[32 * HF + 4 * k + 3] += r.w;
if (k & 1) stm_pair(acc + 32 * HF + 8 * (k >> 1), tile, k >> 1);
}
ECK(11)
stm_finish(HF, tile);
};
#ifdef WQX_S4DBG
#define S4ST(v) if (p.dbg && t == 0) { *(volatile long long*)(p.dbg + b * DBGW + 8 + h) = (v); }
#else
#define S4ST(v)
#endif
auto epi4 = [&](auto ksc) {
constexpr int KS = decltype(ksc)::value, P = KS >> 1, C = KS & 1;
S4ST(1)
constexpr int UOWN = 2 * C + P, UPP = 2 * (1 - C) + P, UX1 = 2 * C + 1 - P, UX2 = 2 * (1 - C) + 1 - P;
constexpr int KS1 = 2 * (1 - P) + C, KS2 = 2 * (1 - P) + 1 - C;
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
ECK(8)
{
const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), (uint32_t)(C ^ 1)), bar = mapa(s2u(&rbar[8 * h]), (uint32_t)(C ^ 1));
#pragma unroll
for (int k = 0; k < 4; k++) st_async4(dst + k * 2048, acc[16 * UPP + 4 * k], acc[16 * UPP + 4 * k + 1], acc[16 * UPP + 4 * k + 2], acc[16 * UPP + 4 * k + 3], bar);
}
S4ST(2)
mbar_wait(s2u(epbar), 0);
const unsigned ep = lds32(s2u(epw));
S4ST(3)
{
uint32_t* d1 = (uint32_t*)p.stg + ((((size_t)rt * 4 + KS1) * 2 + 0) * 2 + h) * 4096 + t * 4;
uint32_t* d2 = (uint32_t*)p.stg + ((((size_t)rt * 4 + KS2) * 2 + 1) * 2 + h) * 4096 + t * 4;
#pragma unroll
for (int k = 0; k < 8; k++) {
asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(d1 + 512 * k), "r"(__float_as_uint(acc[16 * UX1 + 2 * k])), "r"(ep),
"r"(__float_as_uint(acc[16 * UX1 + 2 * k + 1])), "r"(ep) : "memory");
asm volatile("st.global.cg.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(d2 + 512 * k), "r"(__float_as_uint(acc[16 * UX2 + 2 * k])), "r"(ep),
"r"(__float_as_uint(acc[16 * UX2 + 2 * k + 1])), "r"(ep) : "memory");
}
}
ECK(9)
if (tid == 0) WQX_TS(3)
S4ST(4)
mbar_wait_cl(s2u(&rbar[8 * h]), 0);
ECK(10)
S4ST(6)
if (t == 0) {
const uint32_t* q1 = (const uint32_t*)p.stg + ((((size_t)rt * 4 + KS) * 2 + 0) * 2 + h) * 4096 + (7 * 128 + 127) * 4;
const uint32_t* q2 = (const uint32_t*)p.stg + ((((size_t)rt * 4 + KS) * 2 + 1) * 2 + h) * 4096 + (7 * 128 + 127) * 4;
asm volatile("{ .reg .pred P, Q; .reg .u32 n, e0, e1, a, b; mov.u32 n, 0;\n"
"R_%=: ld.volatile.global.v2.u32 {a, e0}, [%0];\n"
"ld.volatile.global.v2.u32 {b, e1}, [%1];\n"
"setp.ne.u32 P, e0, %2; setp.ne.or.u32 P, e1, %2, P;\n"
"@!P bra D_%=;\n"
"nanosleep.u32 200;\n"
"add.u32 n, n, 1; setp.gt.u32 Q, n, 16777216; @Q trap; bra R_%=;\n"
"D_%=: }" :: "l"(q1), "l"(q2), "r"(ep) : "memory");
}
S4ST(5)
asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
{
const uint32_t* s1 = (const uint32_t*)p.stg + ((((size_t)rt * 4 + KS) * 2 + 0) * 2 + h) * 4096 + t * 4;
const uint32_t* s2 = (const uint32_t*)p.stg + ((((size_t)rt * 4 + KS) * 2 + 1) * 2 + h) * 4096 + t * 4;
float g[16];
#pragma unroll
for (int k = 0; k < 8; k++) {
uint32_t a0, e0, a1, e1, b0, f0, b1, f1;
asm volatile("{ .reg .pred P, Q; .reg .u32 n; mov.u32 n, 0;\n"
"R_%=: ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%8];\n"
"ld.volatile.global.v4.u32 {%4, %5, %6, %7}, [%9];\n"
"setp.ne.u32 P, %1, %10; setp.ne.or.u32 P, %3, %10, P; setp.ne.or.u32 P, %5, %10, P; setp.ne.or.u32 P, %7, %10, P;\n"
"@!P bra D_%=;\n"
"nanosleep.u32 64;\n"
"add.u32 n, n, 1; setp.gt.u32 Q, n, 16777216; @Q trap; bra R_%=;\n"
"D_%=: }"
: "=r"(a0), "=r"(e0), "=r"(a1), "=r"(e1), "=r"(b0), "=r"(f0), "=r"(b1), "=r"(f1)
: "l"(s1 + 512 * k), "l"(s2 + 512 * k), "r"(ep) : "memory");
g[2 * k] = __uint_as_float(a0) + __uint_as_float(b0);
g[2 * k + 1] = __uint_as_float(a1) + __uint_as_float(b1);
}
ECK(11)
if (tid == 0) WQX_TS(4)
S4ST(7)
#pragma unroll
for (int k = 0; k < 4; k++) {
const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
acc[16 * UOWN + 4 * k] = (acc[16 * UOWN + 4 * k] + r.x) + g[4 * k];
acc[16 * UOWN + 4 * k + 1] = (acc[16 * UOWN + 4 * k + 1] + r.y) + g[4 * k + 1];
acc[16 * UOWN + 4 * k + 2] = (acc[16 * UOWN + 4 * k + 2] + r.z) + g[4 * k + 2];
acc[16 * UOWN + 4 * k + 3] = (acc[16 * UOWN + 4 * k + 3] + r.w) + g[4 * k + 3];
}
}
ECK(12)
const uint32_t tile = stm_tile();
stm_pair(acc + 16 * UOWN, tile, 0);
stm_pair(acc + 16 * UOWN + 8, tile, 1);
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
if (t == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(32 * UOWN), "r"(tile) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
};
if constexpr (S == 4) {
if constexpr (ABL & 16) {
const int u = 2 * (ks & 1) + (ks >> 1);
const uint32_t tile = stm_tile();
if (u == 0) { stm_pair(acc + 0, tile, 0); stm_pair(acc + 8, tile, 1); }
else if (u == 1) { stm_pair(acc + 16, tile, 0); stm_pair(acc + 24, tile, 1); }
else if (u == 2) { stm_pair(acc + 32, tile, 0); stm_pair(acc + 40, tile, 1); }
else { stm_pair(acc + 48, tile, 0); stm_pair(acc + 56, tile, 1); }
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
if (t == 0) {
asm volatile("cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%1, %2}], [%3];"
:: "l"((uint64_t)&omap), "r"(rt * 128 + 64 * h), "r"(32 * u), "r"(tile) : "memory");
asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}
} else {
if (ks == 0) epi4(std::integral_constant<int, 0>{});
else if (ks == 1) epi4(std::integral_constant<int, 1>{});
else if (ks == 2) epi4(std::integral_constant<int, 2>{});
else epi4(std::integral_constant<int, 3>{});
}
} else if constexpr (S == 2) {
uint32_t c;
asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(c));
if constexpr (!(ABL & 16)) {
asm volatile("barrier.cluster.wait.aligned;" ::: "memory");
ECK(8)
const uint32_t dst = mapa(myrecv + (uint32_t)(t * 16), c ^ 1u), bar = mapa(s2u(&rbar[8 * h]), c ^ 1u);
if (c == 0) {
#pragma unroll
for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[32 + 4 * k], acc[33 + 4 * k], acc[34 + 4 * k], acc[35 + 4 * k], PR ? bar + 8 * k : bar);
} else {
#pragma unroll
for (int k = 0; k < 8; k++) st_async4(dst + k * 2048, acc[4 * k], acc[1 + 4 * k], acc[2 + 4 * k], acc[3 + 4 * k], PR ? bar + 8 * k : bar);
}
ECK(9)
if (tid == 0) WQX_TS(3)
if constexpr (PR) {
if (c == 0) recv_pipe(std::integral_constant<int, 0>{}); else recv_pipe(std::integral_constant<int, 1>{});
goto epi_done;
}
mbar_wait_cl(s2u(&rbar[8 * h]), 0);
ECK(10)
if (tid == 0) WQX_TS(4)
if (c == 0) {
#pragma unroll
for (int k = 0; k < 8; k++) {
const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
acc[4 * k] += r.x; acc[4 * k + 1] += r.y; acc[4 * k + 2] += r.z; acc[4 * k + 3] += r.w;
}
} else {
#pragma unroll
for (int k = 0; k < 8; k++) {
const float4 r = lds128f(myrecv + (uint32_t)(k * 2048 + t * 16));
acc[32 + 4 * k] += r.x; acc[33 + 4 * k] += r.y; acc[34 + 4 * k] += r.z; acc[35 + 4 * k] += r.w;
}
}
ECK(11)
if constexpr (!DS && !STM) asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
}
if constexpr (STM) { if (c == 0) store_stm(0); else store_stm(1); }
else { if (c == 0) store_half(0, myrecv); else store_half(1, myrecv); }
epi_done:;
} else {
store_half(0, myrecv);
store_half(1, myrecv + 8192);
}
if (!DS && !DSW && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
if constexpr (S == 4 || (S == 2 && (ABL & 268435456))) {
if constexpr (!(ABL & 16)) {
asm volatile("barrier.cluster.arrive.release.aligned;" ::: "memory");
asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
}
ECK(13)
if (tid == 0) WQX_TS(6)
}
}
static PFN_cuTensorMapEncodeTiled_v12000 wqx_get_encode() {
static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
if (!fn) {
cudaDriverEntryPointQueryResult q;
cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
}
return fn;
}
void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg,
torch::Tensor sync) {
const int m = x.size(0), K = x.size(1), N = out.size(1);
TORCH_CHECK(m >= 1 && m <= 128, "wqx: m <= 128");
TORCH_CHECK(N % 128 == 0 && K == KB * 64, "wqx: shape");
const int RT = N / 128;
const int G = RT * (int)S;
wqx::Params p;
p.w = (const uint8_t*)w.data_ptr();
p.esc = (const uint32_t*)esc.data_ptr();
p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
p.m = m; p.N = N; p.KB = (int)KB; p.RT = RT;
p.out = (__nv_bfloat16*)out.data_ptr();
p.x = (const __nv_bfloat16*)x.data_ptr();
p.K = K;
TORCH_CHECK(S == 1 || S == 2 || S == 4, "wqx: S = 1, 2 or 4");
if (S == 4) {
TORCH_CHECK(stg.numel() >= (int64_t)RT * 4 * 2 * 2 * 4096 && stg.scalar_type() == torch::kFloat32, "wqx: S = 4 staging buffer (LL words; zeroed once: epoch 0 never matches)");
TORCH_CHECK(sync.numel() >= (int64_t)G * 3 && sync.scalar_type() == torch::kInt32, "wqx: S = 4 sync buffer (zeroed once)");
p.stg = (float*)stg.data_ptr();
p.tick = (unsigned*)sync.data_ptr();
p.flg = (unsigned*)sync.data_ptr() + G;
} else {
p.stg = nullptr; p.tick = nullptr; p.flg = nullptr;
}
TORCH_CHECK(kbs.numel() == 0 || (kbs.numel() == S + 1 && kbs.device().is_cpu()), "wqx: kbs");
for (int r = 0; r <= S; r++) p.kb[r] = kbs.numel() ? (int)kbs.data_ptr<int64_t>()[r] : (int)((r * KB) / S);
for (int r = S + 1; r < 16; r++) p.kb[r] = (int)KB;
TORCH_CHECK(p.kb[0] == 0 && p.kb[S] == KB, "wqx: kbs must span [0, KB]");
for (int r = 0; r < S; r++) TORCH_CHECK(p.kb[r + 1] - p.kb[r] >= 4 && (p.kb[r + 1] - p.kb[r]) % 2 == 0,
"wqx: each rank needs an even k-block count >= 4");
p.base4 = (uint32_t)base * 0x01010101u;
CUtensorMap xmap, omap, xmap2;
p.nsub = (m + 31) / 32;
{
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
cuuint32_t box[2] = {64, 32};
cuuint32_t estr[2] = {1, 1};
CUresult r = wqx_get_encode()(&xmap2, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "wqx: x sub-box tensor map failed ", (int)r);
}
{
cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)K * 2};
const int rb = m < 128 ? ((m + 7) & ~7) : 128;
p.xtb = (uint32_t)rb * 128u;
cuuint32_t box[2] = {64, (cuuint32_t)rb};
cuuint32_t estr[2] = {1, 1};
CUresult r = wqx_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "wqx: x tensor map failed ", (int)r);
}
{
cuuint64_t dims[2] = {(cuuint64_t)N, (cuuint64_t)m};
cuuint64_t strides[1] = {(cuuint64_t)N * 2};
cuuint32_t box[2] = {64, (cuuint32_t)(S == 4 ? 32 : 64)};
cuuint32_t estr[2] = {1, 1};
CUresult r = wqx_get_encode()(&omap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, out.data_ptr(), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "wqx: out tensor map failed ", (int)r);
}
auto st = at::cuda::getCurrentCUDAStream();
#define WQXL(ws, xs, s, ab)                                                                                            \
if (WS == ws && XS == xs && S == s && abl == ab) {                                                                  \
using GG = wqx::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), (s) == 4 ? 16384 : 32768>;                                                           \
auto kf = wqx::kern<ws, xs, s, ab>;                                                                               \
static bool init = false;                                                                                         \
if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, GG::SMEM); init = true; }     \
cudaLaunchConfig_t cfg = {};                                                                                      \
cfg.gridDim = dim3(G); cfg.blockDim = dim3(wqx::THREADS); cfg.dynamicSmemBytes = GG::SMEM;                      \
cfg.stream = st;                                                                                                  \
cudaLaunchAttribute at[1];                                                                                        \
at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (s) >= 2 ? 2 : 1;                       \
at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \
cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;                                                                     \
cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap, xmap2);                                               \
TORCH_CHECK(e == cudaSuccess, "wqx launch failed: ", cudaGetErrorString(e));                                      \
return;                                                                                                           \
}
WQX_LIST(WQXL)
TORCH_CHECK(false, "wqx: no instantiation WS=", WS, " XS=", XS, " S=", S, " abl=", abl);
}
