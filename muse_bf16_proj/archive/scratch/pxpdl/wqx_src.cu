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
"""
UK_CPP = """
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);
void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
             int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg,
             torch::Tensor sync);
void uk_set_carve(int64_t c);
"""
_uk = None

def _uk_mod():
    global _uk
    if _uk is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _uk = load_inline("muse_layer_v388_uk", cpp_sources=UK_CPP, cuda_sources=UK_SRC, functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    return _uk

def _uk__d9(units):
    u = units.clone()
    shp = u.shape
    v = u.view(-1, 1536)
    c = v[:, 1024:].contiguous().view(-1, 4).to(torch.int32)
    e0, s0, e8, s8 = c & 7, (c >> 3) & 1, (c >> 4) & 7, (c >> 7) & 1
    n_ = e0 | (torch.roll(s8, shifts=1, dims=1) << 3) | (e8 << 4) | (s0 << 7)
    v[:, 1024:] = n_.to(torch.uint8).view(-1, 512)
    return u.view(shp)

def _uk_decode_units(units, base, N, K):
    S, KB = N // 16, K // 64
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    lbg, lbg8, cw = t[:, :, 0], t[:, :, 1], t[:, :, 2]
    cg, cg8 = cw & 15, cw >> 4

    def hb(code):
        return ((code >> 3) << 7) | ((code & 7) + base)

    vg = (hb(cg) << 8) | lbg
    vg8 = (hb(cg8) << 8) | lbg8
    v = torch.stack([vg, vg8], dim=2)
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(N, K)
    return v.to(torch.int16).view(torch.bfloat16)

def _uk_compress_bf16(w: torch.Tensor):
    N, K = w.shape
    assert N % 16 == 0 and K % 64 == 0
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    lb5 = lb.view(S, 16, KB, 4, 16)
    c5 = code.view(S, 16, KB, 4, 16)
    p0 = lb5[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lb5[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (c5[:, 0:8] | (c5[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    elb = lb[rows, cols].long()
    dec = _uk_decode_units(units, base, N, K).view(torch.int16).to(torch.int32) & 0xFFFF
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "compression is not lossless"
    return dict(units=_uk__d9(units), base=base, rows=rows, cols=cols, hb=ehb, lb=elb, N=N, K=K, S=S, KB=KB)

def _uk_perm_lane_elem(rows, cols):
    g = rows & 7
    p = (rows >> 3) & 1
    c4 = (cols & 63) >> 4
    b = cols & 15
    lane = g * 4 + c4
    s, bb = b >> 2, b & 3
    r = p + 2 * (bb >> 1)
    e = s * 8 + r * 2 + (bb & 1)
    return lane, e

def _uk__records(cta, w, n, rows, cols, hb, lb, G, NW=16, lane_elem=None):
    lane, elem = (lane_elem or _uk_perm_lane_elem)(rows, cols)
    assert (n.numel() == 0) or int(n.max()) < 255
    rec = n | (lane << 8) | (elem << 13) | (hb << 18)
    gid = cta * NW + w
    order = torch.argsort(gid * 4096 + n)
    rec, gid, lbs = rec[order], gid[order], lb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert counts.numel() == G * NW and int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.zeros((G * NW, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = rec
    tab[gid, pos, 1] = lbs
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()

def _uk_plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR=1):
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    return _uk__records((strip // WR) * CS + rank, w * WR + strip % WR, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)

def _uk__knat(dev):
    c = torch.arange(4).view(4, 1)
    b = torch.arange(16).view(1, 16)
    return (16 * (b >> 2) + 2 * c + (b & 1) + 8 * ((b >> 1) & 1)).to(dev)

def _uk_compress_nat(w: torch.Tensor):
    N, K = w.shape
    S, KB = N // 16, K // 64
    u = w.contiguous().view(torch.int16).to(torch.int32) & 0xFFFF
    hb = u >> 8
    lb = u & 0xFF
    e7 = hb & 0x7F
    sign = hb >> 7
    cnt = torch.bincount(e7.flatten(), minlength=128).cpu()
    win = torch.stack([cnt[b:b + 8].sum() for b in range(121)])
    base = int(win.argmax())
    e3 = e7 - base
    ok = (e3 >= 0) & (e3 <= 7)
    code = torch.where(ok, (sign << 3) | e3.clamp(0, 7), sign << 3)
    kn = _uk__knat(w.device)
    lbk = lb.view(S, 16, KB, 64)[:, :, :, kn]
    ck = code.view(S, 16, KB, 64)[:, :, :, kn]
    p0 = lbk[:, 0:8].permute(0, 2, 1, 3, 4)
    p1 = lbk[:, 8:16].permute(0, 2, 1, 3, 4)
    p2 = (ck[:, 0:8] | (ck[:, 8:16] << 4)).permute(0, 2, 1, 3, 4)
    units = torch.stack([p0, p1, p2], dim=2).contiguous().to(torch.uint8).view(S, KB, 1536)
    idx = (~ok).nonzero()
    rows, cols = idx[:, 0].long(), idx[:, 1].long()
    ehb = hb[rows, cols].long()
    t = units.view(S, KB, 3, 8, 4, 16).to(torch.int32)
    def hbf(cd):
        return ((cd >> 3) << 7) | ((cd & 7) + base)
    vg = (hbf(t[:, :, 2] & 15) << 8) | t[:, :, 0]
    vg8 = (hbf(t[:, :, 2] >> 4) << 8) | t[:, :, 1]
    v = torch.stack([vg, vg8], dim=2)
    v = v.permute(0, 2, 3, 1, 4, 5).reshape(S, 16, KB, 4, 16)
    dec = torch.empty((S, 16, KB, 64), dtype=torch.int32, device=w.device)
    dec[:, :, :, kn] = v
    dec = dec.view(N, K)
    dec[rows, cols] = (ehb.to(torch.int32) << 8) | lb[rows, cols]
    assert torch.equal(dec, u), "natural compression is not lossless"
    return dict(units=_uk__d9(units), base=base, rows=rows, cols=cols, hb=ehb, N=N, K=K, S=S, KB=KB)

def _uk_nat_lane_elem(rows, cols):
    g = rows & 7
    p = (rows >> 3) & 1
    kk = cols & 63
    s = kk >> 4
    rem = kk & 15
    hi8 = rem >> 3
    low = rem & 7
    c = low >> 1
    h = low & 1
    lane = g * 4 + c
    e = s * 8 + (p + 2 * hi8) * 2 + h
    return lane, e

def _uk_wg_units(units, NWG):
    S, KB, _ = units.shape
    return units.view(S // (4 * NWG), 4 * NWG, KB, 1536).permute(0, 2, 1, 3).contiguous()

def _uk_wq_stream(un, KB, CL):
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.reshape(RG, KB, WB)
    KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
    st_ = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
        st_[:kb1 - kb0, kp::CL] = u3[:, kb0:kb1].permute(1, 0, 2)
    return st_.contiguous()

def _uk_plan_wq(S, KB, NWG, CL, rows, cols, hb, KQ=1):
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    NCW = 4 * NWG
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    starts = torch.tensor([(k * KB) // CL for k in range(CL + 1)], dtype=torch.int64)
    ks = torch.searchsorted(starts, kb, right=True) - 1
    n = kb - starts[ks]
    lane, elem = _uk_nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S // NCW) * CL * KQ
    gid = ((rg * CL + ks) * KQ + n % KQ) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wq: too many escapes for one warp: {int(counts.max())}"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    nxt[o2] = nxt_sorted
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    out = torch.cat([tab, fw], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()

def _uk_plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR=1, ESR=16):
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    G, NW = (S // WR) * CS, WK * WR
    gid = ((strip // WR) * CS + rank) * NW + w * WR + strip % WR
    kloc = n * 64 + cols % 64
    assert kloc.numel() == 0 or int(kloc.max()) < 1024, "VE: warp k range above 1024"
    rec = (rows % 16) | (kloc << 4) | (hb.long() << 14) | (lb.long() << 22)
    order = torch.argsort(gid, stable=True)
    gid, rec = gid[order], rec[order]
    cnt = torch.bincount(gid, minlength=G * NW)
    assert cnt.numel() == G * NW and int(cnt.max()) <= ESR, "VE: too many escapes in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.long)
    start[1:] = torch.cumsum(cnt, 0)
    pos = torch.arange(rec.numel()) - start[gid]
    tab = torch.full((G * NW, ESR), -1, dtype=torch.int64)
    tab[gid, pos] = rec
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()

_QRD_CFG = {8: (1, 1, 16, 1, 229 | (1 << 23)), 16: (2, 1, 4, 4, 50275 | (1 << 23))}
_QLEAN = int(os.environ.get("MUSE_QLEAN", "1"))
_QNEW = int(os.environ.get("MUSE_QNEW", "1"))

def _safe_prep(fn, st, w):
    before = set(st)
    try:
        fn(st, w)
    except Exception as e:
        for k in set(st) - before:
            del st[k]
        print(f"prepare: {fn.__name__} failed ({type(e).__name__}: {str(e)[:120]}); using the fallback kernels", flush=True)

def _uk_prepare_qkv(st, w):
    dev = w.device
    comp = _uk_compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    for b, (MT, ST, WK, CS, code) in _QRD_CFG.items():
        assert (code >> 23) & 1 and not (code >> 27) & 1, "qkv rd: VE codes only (bit 27 is not lossless)"
        WR = 1 << ((code >> 11) & 3)
        KU = KB // CS // WK
        assert KU * CS * WK == KB and S % WR == 0
        st[f"uk_q{b}_units"] = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
        st[f"uk_q{b}_esc"] = _uk_plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR).to(dev)
    st["uk_q_base"], st["uk_q_KB"] = comp["base"], KB
    if _QWQ:
        cn = _uk_compress_nat(w.contiguous())
        assert cn["base"] == comp["base"]
        st["uk_qwq_units"] = _uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 3)
        st["uk_qwq_esc"] = _uk_plan_wq(S, KB, 1, 3, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
        st["uk_qwq_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)

def _uk_qkv(st, x, out):
    T = x.shape[0]
    b = 8 if T <= 8 else 16
    MT, ST, WK, CS, code = _QRD_CFG[b]
    if b == 8 and _QNEW:
        code = (613 if T == 1 else 741) | (1 << 23) | (1 << 53)
    elif b == 8 and (_QLEAN > 1 or (_QLEAN and T == 1)):
        code |= 1 << 53
    _uk_mod().rd_run(st[f"uk_q{b}_units"], x, out, st[f"uk_q{b}_esc"], st["uk_q_KB"], st["uk_q_base"], MT, ST, WK, CS, 1, code)

def _uk_prepare(st, w):
    dev = w.device
    comp = _uk_compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    WK, CS, WR = 4, 1, 1
    KU = KB // CS // WK
    st["uk_rd_units"] = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
    pr_ = _uk_plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0]
    assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
    st["uk_rd_esc"] = pr_[:, :16].contiguous().to(dev)
    cn = _uk_compress_nat(w.contiguous())
    assert cn["base"] == comp["base"]
    st["uk_wq_units"] = _uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 1)
    st["uk_wq_esc"] = _uk_plan_wq(S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
    st["uk_base"], st["uk_KB"] = comp["base"], KB
    st["uk_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    st["uk_out"] = torch.empty((32, HIDDEN), dtype=torch.bfloat16, device=dev)
    if _UKUNP & 8:
        try:
            starts = _uk_wqg_starts(KB, 2, 2, 0)
            st["uk_wqx"] = (_uk_wqg_stream(_uk_wg_units(cn["units"], 2), starts, 2),
                            _uk_plan_wqx(S, KB, starts, comp["rows"], comp["cols"], comp["hb"]).to(dev),
                            torch.tensor(starts, dtype=torch.int64))
            st["uk_wqx_dum"] = (torch.zeros(1, dtype=torch.float32, device=dev), torch.zeros(1, dtype=torch.int32, device=dev))
        except AssertionError as e:
            print("wqx off:", e, flush=True)

def _uk_wqg_starts(KB, S, CL=2, skew=0):
    cnt = [((r + 1) * KB) // S - (r * KB) // S for r in range(S)]
    owners = [0, 1] if CL == 2 else [0]
    writers = [r for r in range(S) if r not in owners]
    for i in range(skew * len(owners) if writers else 0):
        o = owners[i % len(owners)]
        w = max(writers, key=lambda r: (cnt[r], -r))
        if cnt[w] <= 2:
            break
        cnt[o] += 1
        cnt[w] -= 1
    st = [0]
    for c in cnt:
        st.append(st[-1] + c)
    assert st[-1] == KB
    return st

def _uk_wqg_stream(un, starts, GW=1):
    RG, KB = un.shape[0], un.shape[1]
    S = len(starts) - 1
    WB = un.shape[2] * un.shape[3]
    u3 = un.reshape(RG, KB, WB)
    KBm = max(starts[r + 1] - starts[r] for r in range(S))
    KBm = (KBm + GW - 1) // GW * GW
    st_ = torch.zeros((KBm, RG * S, WB), dtype=un.dtype, device=un.device)
    for kp in range(S):
        kb0, kb1 = starts[kp], starts[kp + 1]
        st_[:kb1 - kb0, kp::S] = u3[:, kb0:kb1].permute(1, 0, 2)
    if GW > 1:
        st_ = st_.view(KBm // GW, GW, RG * S, WB).permute(0, 2, 1, 3)
    return st_.contiguous()

def _uk_plan_wqx(S_strips, KB, starts, rows, cols, hb, NCW=8, UB=1):
    rows, cols, hb = rows.cpu().long(), cols.cpu().long(), hb.cpu().long()
    S = len(starts) - 1
    strip, kb = rows // 16, cols // 64
    rg, w = strip // NCW, strip % NCW
    st = torch.tensor(starts, dtype=torch.int64)
    ks = torch.searchsorted(st, kb, right=True) - 1
    n = kb - st[ks]
    lane, elem = _uk_nat_lane_elem(rows, cols)
    lane, elem = lane.long(), elem.long()
    G = (S_strips // NCW) * S
    gid = (rg * S + ks) * NCW + w
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NCW)
    assert int(counts.max()) <= 32, f"wqx: too many escapes for one warp: {int(counts.max())}"
    assert gid.numel() == 0 or int(n.max()) < 64, "wqx: local k-block index must be < 64 (escape mask)"
    start = torch.zeros(G * NCW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    same_l = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    nxt_sorted = torch.full_like(pos, 63)
    nxt_sorted[:-1] = torch.where(same_l, pos[o2][1:], torch.full_like(pos[o2][1:], 63))
    samek_sorted = torch.zeros_like(pos)
    samek_sorted[:-1] = (same_l & (n[o2][1:] // UB == n[o2][:-1] // UB)).long()
    nxt = torch.full_like(pos, 63)
    samek = torch.zeros_like(pos)
    nxt[o2] = nxt_sorted
    samek[o2] = samek_sorted
    rec = n | (samek << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.full((G * NCW, 32), 0xFFFFFFFF, dtype=torch.int64)
    tab[gid, pos] = rec
    firstpos = torch.full((G * NCW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NCW, 8, 4)
    fw = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    km = torch.zeros(G * NCW, dtype=torch.int64)
    for g_, n_ in zip(gid.tolist(), n.tolist()):
        km[g_] |= (1 << n_)
    lo = km & 0xFFFFFFFF
    hi = (km >> 32) & 0xFFFFFFFF
    out = torch.cat([tab, fw, lo[:, None], hi[:, None], torch.zeros((G * NCW, 2), dtype=torch.int64)], dim=1)
    return torch.where(out >= 2**31, out - 2**32, out).to(torch.int32).contiguous()

def _uk_unp(st, x, out):
    m = x.shape[0]
    if m <= _UNP_RDMAX:
        _uk_mod().rd_run(st["uk_rd_units"], x, out, st["uk_rd_esc"], st["uk_KB"], st["uk_base"], 2, 2, 4, 1, 1, 49)
    else:
        nt, ws = (32, 16) if m <= 32 else (128, 12)
        _uk_mod().wq_run(st["uk_wq_units"], x, out, st["uk_wq_esc"], st["uk_KB"], st["uk_base"], nt, 1, 1, ws, 8, st["uk_dbg"],
                         (1 << 16) | (4 << 20) | (1 << 24))

_NOZERO = [None]
_UNP_RDMAX = int(os.environ.get("MUSE_UNP_RDMAX", "8"))
_RIKMAX = int(os.environ.get("MUSE_RIKMAX", "0"))
_OPREW = int(os.environ.get("MUSE_OPREW", "6"))
_BND7 = int(os.environ.get("MUSE_BND7", "1"))
_S1R = int(os.environ.get("MUSE_S1R", "1"))
_BND7_NT = int(os.environ.get("MUSE_BND7_NT", "0"))

def _bnd7_nt(T):
    return _BND7_NT if _BND7_NT else (1024 if T <= 132 else 512 if T <= 264 else 0)

_BND5 = int(os.environ.get("MUSE_BND5", "1"))
_MOE8_FUSE2 = int(os.environ.get("MUSE_MOE8_FUSE2", "0"))
_UCZ = int(os.environ.get("MUSE_UCZ", "1"))
_LCE = int(os.environ.get("MUSE_LCE", "0"))
_PCAP = int(os.environ.get("MUSE_PCAP", "0"))
_OPCAP = int(os.environ.get("MUSE_OPCAP", "0"))
_OPDEC = int(os.environ.get("MUSE_OPDEC", "0"))
_PDEC = int(os.environ.get("MUSE_PDEC", "0"))
_OPDEC8 = int(os.environ.get("MUSE_OPDEC8", "1"))
_OPCAP8 = int(os.environ.get("MUSE_OPCAP8", "4"))
_OPCAP1 = int(os.environ.get("MUSE_OPCAP1", "2"))
_PDEC8 = int(os.environ.get("MUSE_PDEC8", "1"))
_PCAP8 = int(os.environ.get("MUSE_PCAP8", "4"))
_PCAP1 = int(os.environ.get("MUSE_PCAP1", "0"))

def _opc_field(T):
    dec, cap = (_OPDEC8, (_OPCAP1 if (T == 1 and _OPCAP1) else _OPCAP8)) if T <= 8 else (_OPDEC, _OPCAP)
    return cap | (128 if (dec and cap) else 0)

def _pc_field(T):
    dec, cap = (_PDEC8, (_PCAP1 if (T == 1 and _PCAP1) else _PCAP8)) if T <= _PC8T else (_PDEC, _PCAP)
    return cap | (128 if (dec and cap) else 0)
_ODELAY_MAXT = 8
_ODELAY = 0
_MOERR = int(os.environ.get("MUSE_MOERR", str((6 << 8) | (1 << 16))))
_RTAB = [0]
_MOEBK = int(os.environ.get("MUSE_MOEBK", "1"))
_MOEDQ1 = int(os.environ.get("MUSE_MOEDQ1", "2"))
_MOEDQ1PC = 1
_MOEX = int(os.environ.get("MUSE_MOEX", "16"))
_MOEX_PRE = []
_MOEV = 2
_M8FIXV = 2
_MOEWMIX = 2
_MOEWMIXT = 128
_MOEWMIXS = 0
_MOE3 = int(os.environ.get("MUSE_MOE3", "8"))
_MOE4 = int(os.environ.get("MUSE_MOE4", "48"))
_MOE5 = int(os.environ.get("MUSE_MOE5", "33"))
_OLDMOE32 = int(os.environ.get("MUSE_OLDMOE32", "0"))
_MOEL = int(os.environ.get("MUSE_MOEL", "1"))
_PREW = int(os.environ.get("MUSE_PREW", "4"))
_OPS = int(os.environ.get("MUSE_OPS", "2"))
_PSS = int(os.environ.get("MUSE_PSS", "1"))
_PER = int(os.environ.get("MUSE_PER", "1"))
_PDEEP8 = int(os.environ.get("MUSE_PDEEP8", "0"))
_PDEEP16 = int(os.environ.get("MUSE_PDEEP16", "0"))
_XUP = int(os.environ.get("MUSE_XUP", "1"))
_PSS16 = int(os.environ.get("MUSE_PSS16", "2"))
_BND4_ET = int(os.environ.get("MUSE_BND4_ET", "1"))
_UNPACE = int(os.environ.get("MUSE_UNPACE", "2"))
_CDR = int(os.environ.get("MUSE_CDR", "1"))
_CDR_MINT = int(os.environ.get("MUSE_CDR_MINT", "1"))
_UZK = int(os.environ.get("MUSE_UZK", "4"))
_UFL = int(os.environ.get("MUSE_UFL", "0"))
_BND4_ETT = int(os.environ.get("MUSE_BND4_ETT", "16"))
_PC8T = int(os.environ.get("MUSE_PC8T", "16"))
_PREW_E = int(os.environ.get("MUSE_PREW_E", "8"))
_XFIRST_C = int(os.environ.get("MUSE_XFIRST_C", "1"))
_XFIRST_W = int(os.environ.get("MUSE_XFIRST_W", "1"))

_A_SPLIT = None
_A_MAX_CLUSTERS = {16: 14, 8: 30, 4: 60, 2: 132, 1: 264}

def _sib_split(batch, length, cfg, max_pages, ngrp):
    if _A_SPLIT is not None:
        return _A_SPLIT
    window = cfg["window"]
    keys = (window + length - 1) if window else max_pages * cfg["page_size"]
    units = batch * ngrp
    per_sm = 2 if length == 1 else 1
    per = max(1, min(keys // 128, 128 * per_sm // units))
    best = (0, 1, 1)
    for c in ((16, 8, 4, 2, 1) if length == 1 else (16, 8, 4, 2)):
        if c > per:
            continue
        k = min(per // c, _A_MAX_CLUSTERS[c] * per_sm // 2 // units, 16)
        if k >= 1 and k * c > best[0]:
            best = (k * c, k, c)
    if best[0] == 0 and length != 1:
        best = (2, 1, 2)
    return best[1], best[2]

_A_MAX_CLUSTERS_H = {2: {16: 14, 8: 30, 4: 62, 2: 132, 1: 264}, 1: {16: 7, 12: 7, 8: 15, 7: 15, 6: 17, 5: 22, 4: 30, 3: 39, 2: 66, 1: 132}}
_A_OCC8H = 1
_A_HEADF_K, _A_HEADF_C = 15, 4
_A_HEADF_SPLITS = {1: (15, 4)}
_A_D1F_K, _A_D1F_C = 14, 16
_A_DECODE1_FULL_SPLIT = (14, 16)
G3 = True
G3_BATCHES = (1, 16)
_A_DEEP_HEADF = False
_A_SLIDE8_C = {1: 12}
SORT_L1 = True
HIDDEN_SORT = True
_A_ATTN8Q = True
_A_Q_CREG = 104
_A_SPLITPROD_BATCHES = (16, 32)
_A_L1_RING2 = ()
_A_SHALLOW_L1 = False
_A_GATHER2_MIN_BATCH = 1

_A_MAX_CLUSTERS_L1 = {16: 14, 12: 16, 8: 30, 7: 32, 6: 39, 5: 47, 4: 62, 3: 79, 2: 132, 1: 264}
_A_SLIDE1_SINGLE = False
ONEH_B1 = int(os.environ.get("MUSE_ONEH_B1", "0"))
_A_PQ = True
_A_PQ0_MINB = int(os.environ.get("MUSE_A_PQ0_MINB", "16"))
_A_PQ0_PRE = int(os.environ.get("MUSE_A_PQ0_PRE", "0"))
_A_PQ0_B1 = int(os.environ.get("MUSE_A_PQ0_B1", "1"))
_A_SLIDE_ST3 = tuple(int(v) for v in os.environ.get("MUSE_A_SLIDE_ST3", "").split(",") if v)
_A_FXS = int(os.environ.get("MUSE_A_FXS", "4"))
SL1_C16 = None; SL1_C32 = None; SL8_C16 = None; SL8_C32 = None
F1_K16 = None; F1_C16 = None; F1_K32 = None; F1_C32 = None; F8_K16 = None; F8_C16 = None; F8_K32 = None; F8_C32 = None

def _sib_split1_sliding(batch, ngrp, keys):
    if _A_SPLIT is not None:
        return _A_SPLIT
    units = batch * ngrp
    best = (0, 1, 1)
    for c, mx in _A_MAX_CLUSTERS_L1.items():
        if c > 1 and c * 2 * 64 > keys:
            continue
        if units > mx:
            continue
        if units * c > best[0]:
            best = (units * c, 1, c)
    return best[1], best[2]

def _sib_split8h(batch, hkv, keys):
    units = batch * hkv
    best = (0, 1, 1, 1)
    for occ in ((_A_OCC8H,) if _A_OCC8H else (1, 2)):
        for c, mx in _A_MAX_CLUSTERS_H[occ].items():
            if c > 1 and c * 2 * 64 > keys:
                continue
            if units > mx:
                continue
            if units * c > best[0] or (units * c == best[0] and occ < best[3]):
                best = (units * c, 1, c, occ)
    if _A_SPLIT is not None:
        return _A_SPLIT[0], _A_SPLIT[1], best[3]
    return best[1], best[2], best[3]

_A_LTRIG = 2
_A_LTRIG_SW = int(os.environ.get("MUSE_A_LTRIG_SW", "1"))
_A_SLIDE1_KC = {}
_A_LTRIG8 = 0
_A_SORT_L1 = False
_A_HSORT = int(os.environ.get("MUSE_A_HSORT", "1"))
_A_HSBIG = int(os.environ.get("MUSE_A_HSBIG", "1"))
_A_HSFAST = int(os.environ.get("MUSE_A_HSFAST", "1"))
_A_HSU = int(os.environ.get("MUSE_A_HSU", "12"))
_A_HSU16 = int(os.environ.get("MUSE_A_HSU16", "8"))

_A_G3F = int(os.environ.get("MUSE_A_G3F", "1"))
_BND4_SMALL = True

_OGRID = 116
_OGRID_FULL = 1
_OGT = int(os.environ.get("MUSE_OGT", "8"))
_OGRID16 = int(os.environ.get("MUSE_OGRID16", "116"))
_OGRID8 = int(os.environ.get("MUSE_OGRID8", "132"))

_OWARM = 0
_OWARM_MAXT = 32

_UWARM = 0

_XMOE = int(os.environ.get("MUSE_XMOE", "1"))   # v292: T > 32 MoE on alygg77's public kernel (0: the sibling)
_WCMS = int(os.environ.get("MUSE_WCMS", "0"))
_WCMSU = int(os.environ.get("MUSE_WCMSU", "1"))
_BND6 = int(os.environ.get("MUSE_BND6", "0"))
_BND6_NT = int(os.environ.get("MUSE_BND6_NT", "1024"))
_BND6_MAXT = int(os.environ.get("MUSE_BND6_MAXT", "192"))
_XEW = int(os.environ.get("MUSE_XEW", "0"))
_X_XTRIG = int(os.environ.get("MUSE_XTRIG", "1"))
_X_LFTRIG = int(os.environ.get("MUSE_LFTRIG", "1"))
_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))
_LFK = int(os.environ.get("MUSE_LFK", "1"))
_XFINPP = int(os.environ.get("MUSE_XFINPP", "1"))
_XFINPP_PRE = int(os.environ.get("MUSE_XFINPP_PRE", "0"))
_XRTC_ON = int(os.environ.get("MUSE_XRTC", "1"))
_XRTC_DEF = ((112, 135, 140, 158, 173, 185, 200, 207), (100, 104, 115, 123, 132, 144, 156, 174))
_XRTC = {0: ((82, 105, 110, 128, 143, 155, 170, 177), (70, 74, 85, 93, 102, 114, 126, 144))}
_XGATHC = int(os.environ.get("MUSE_XGATHC", "1"))
_XGATHC_PRE = int(os.environ.get("MUSE_XGATHC_PRE", "0"))
_XEFIN = int(os.environ.get("MUSE_XEFIN", "1"))
_XEFIN_MINT = int(os.environ.get("MUSE_XEFIN_MINT", "9999"))
_XMERGEF_MINT = int(os.environ.get("MUSE_XMERGEF_MINT", "129"))
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))
_XRBN = int(os.environ.get("MUSE_XRBN", "2"))   # v373: XMOE finisher read-back batch (2 = alygg77's)
_XNOFENCE = int(os.environ.get("MUSE_XNOFENCE", "1"))
_YTOK = int(os.environ.get("MUSE_YTOK", "1"))
_XMOE_MINT = int(os.environ.get("MUSE_XMOE_MINT", "17"))
_MPDRY32 = 0
_QCARVE = 58
_QCARVE8 = int(os.environ.get("MUSE_QCARVE8", "70"))
_QRD = int(os.environ.get("MUSE_QRD", "1"))
_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))
_UNPX_MINT = int(os.environ.get("MUSE_UNPX_MINT", "33"))

_MOED3 = 32

def _gpart(st, n, dev):
    g = st.get("gpart")
    if g is None or g.numel() < n:
        g = torch.zeros(max(n, 8 << 20), dtype=torch.float32, device=dev)
        st["gpart"] = g
    return g[:n]

_QLA = int(os.environ.get("MUSE_QLA", "1"))

def _attn_fb(data, qkv, cfg, og):
    B, L, ps, w, th = cfg["batch"], cfg["q_len"], cfg["page_size"], cfg["window"], cfg["rope_theta"]
    dev, u8, f8 = qkv.device, torch.uint8, torch.float8_e4m3fn
    q, k, v, g = qkv.float().split([1024, 128, 128, 1024], -1)
    qp = data["seq_lens"].long()[:, None] + torch.arange(L, device=dev)
    rms = lambda t: t * torch.rsqrt(t.pow(2).mean(-1, keepdim=True) + 1e-5)
    q, k, v = rms(q.reshape(B, L, 16, 64)), rms(k.reshape(B, L, 2, 64)), v.reshape(B, L, 2, 64)
    if th:
        a = qp.float()[..., None, None] * (1.0 / th ** (torch.arange(0, 64, 2, device=dev).float() / 64))
        c, s_ = a.cos(), a.sin()
        rot = lambda t: torch.stack([t[..., 0::2] * c - t[..., 1::2] * s_, t[..., 0::2] * s_ + t[..., 1::2] * c], -1).flatten(-2)
        q, k = rot(q), rot(k)
    q = (q * cfg["qk_scale_factor"]).to(torch.bfloat16).float()
    ks, vs = data["k_scale"].float(), data["v_scale"].float()
    kc, vc = data["k_cache"].view(u8).view(-1, 2, 64), data["v_cache"].view(u8).view(-1, 2, 64)
    pt = data["page_table"].long()
    slot = torch.gather(pt, 1, qp // ps) * ps + qp % ps
    kc[slot.reshape(-1)] = (k / ks).to(f8).view(u8).reshape(-1, 2, 64)
    vc[slot.reshape(-1)] = (v / vs).to(f8).view(u8).reshape(-1, 2, 64)
    if _QLA and _A7 and B * L <= 512:

        c1 = dict(cfg, batch=B * L, q_len=1, tokens=B * L)
        _A7__launch7({"config": c1, "qkv": qkv, "seq_lens": qp.reshape(-1).to(torch.int32), "cache_loc": data["cache_loc"],
                      "k_cache": data["k_cache"], "v_cache": data["v_cache"],
                      "page_table": data["page_table"].repeat_interleave(L, dim=0),
                      "k_scale": data["k_scale"], "v_scale": data["v_scale"]}, pdl=False, out=og.view(B * L, 1, og.shape[1]))
        return
    kp = torch.arange(pt.shape[1] * ps, device=dev)
    out = []
    for b in range(B):
        rows = pt[b, kp // ps] * ps + kp % ps
        K, V = kc[rows].view(f8).float() * ks, vc[rows].view(f8).float() * vs
        vis = kp[None, :] <= qp[b][:, None]
        if w:
            vis = vis & (kp[None, :] > qp[b][:, None] - w)
        att = torch.einsum("lhgd,phd->lhgp", q[b].view(L, 2, 8, 64), K) * cfg["sm_scale"]
        att = att.masked_fill(~vis[:, None, None, :], float("-inf")).softmax(-1)
        out.append(torch.einsum("lhgp,phd->lhgd", att, V).reshape(L, 16, 64))
    og.copy_((rms(torch.stack(out)).reshape(-1, 1024) * torch.sigmoid(g)).to(og.dtype))

def kernel_fn(data, st):
    ext = _load()
    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1))
    cfg = data["config"]
    B, L, T = cfg["batch"], cfg["q_len"], cfg["tokens"]
    dev = data["stream"].device
    if _NOZERO[0] is None:
        _NOZERO[0] = torch.empty(0, device=dev, dtype=torch.float32)
    nf = 1024 if T <= 8 else HIDDEN
    window = cfg["window"]
    ps = cfg["page_size"]
    max_pages = data["page_table"].shape[1]
    occ8, headf, oneh = 0, False, False
    fxs = bool(_A_FXS and L == 1 and window and B in ((16,) if _A_FXS >= 3 else (16, 32)) and ps == 1 and cfg["rope_theta"] and cfg["num_kv_heads"] == 2)
    if fxs:
        Ka, Ca = 1, (8 if B == 16 else 7)
    elif L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:
        Ka, Ca, occ8 = 1, _A_SLIDE8_C[B], 1
    elif L == 8 and window:
        Ka, Ca, occ8 = _sib_split8h(B, 2, window + L - 1)
    elif L == 8 and B in _A_HEADF_SPLITS:
        Ka, Ca = _A_HEADF_SPLITS[B]
        occ8, headf = 1, True
    elif L == 1 and window and B in _A_SLIDE1_KC:
        Ka, Ca = _A_SLIDE1_KC[B]
    elif L == 1 and window and ONEH_B1 and B == 1 and _A_SPLIT is None:
        Ka, Ca, oneh = 1, 16, True
    elif L == 1 and window and _A_SLIDE1_SINGLE:
        Ka, Ca = _sib_split1_sliding(B, 1, window)
    elif L == 1 and not window and B == 1 and _A_SPLIT is None:
        Ka, Ca = _A_DECODE1_FULL_SPLIT
    else:
        Ka, Ca = _sib_split(B, L, cfg, max_pages, 1)
    nctr = B * 2 * Ca
    if T <= GEMV_MAX_T:
        nz = nctr + (-nctr) % 4
        assert nz + 4 <= st["ws0"].numel()
        ert = bool(_ERT and _MOE8 and T == 1 and T <= _MOE8_MAXT and not _MOE8_FUSE2)
        ws0 = st["ws0"][:nz + (4 if ert else 0)]
        rfl = ws0[nz:nz + 4].view(torch.int32) if ert else st["nozi"]
        counter = ws0[:nctr].view(torch.int32)
        assert _BND4_SMALL
        sizes = [T * HIDDEN, T * D_EXPERT, T * N_EXPERTS, T * nf, T * 4 + 4, T * 4 + 4, 4]
        a, p, logits, f, mom1, mom2, mbar = torch.split(st["ws_acc"][:sum(sizes)], sizes)
        a, p, logits, f = (t.view(T, -1) for t in (a, p, logits, f))
        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        qz = None
        if _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_mod().uk_set_carve(_QCARVE8 if (_QCARVE8 and T == 8) else _QCARVE)
            _uk_qkv(st, data["attn_input"], qkv_bf)
            _uk_mod().uk_set_carve(-1)
        else:
            _proj_mod().pj_set_carve(_QCARVE)
            if _QWQ and _QWQ <= T <= 32 and "uk_qwq_units" in st:
                _uk_mod().wq_run(st["uk_qwq_units"], data["attn_input"], qkv_bf, st["uk_qwq_esc"], st["uk_q_KB"], st["uk_q_base"], 32, 1, 3, 16, 16,
                                 st["uk_qwq_dbg"], (1 << 16) | (4 << 20) | (1 << 24))
            else:
                _pj_qkv(st, data["attn_input"], qkv_bf)
            _proj_mod().pj_set_carve(-1)
    else:
        nz = nctr + (-nctr) % 4
        assert nz <= st["ws0"].numel()
        ws0 = st["ws0"][:nz]
        ert, rfl = False, st["nozi"]
        counter = ws0[:nctr].view(torch.int32)
        mom1 = mom2 = mbar = None
        qz = None
        if T == 128 and (_PX & 1):
            qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
            _px_mod().dg_run(st["qkv"], data["attn_input"], qkv_bf, 128, 80, 4, 107, st["nodbg"])
        else:
            qkv_bf = _gemm(st, "qkv", data["attn_input"], torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16))
    gpart = _gpart(st, max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dev)
    og = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
    chunk = -(-max_pages * ps // (Ka * Ca)) if not window else 0
    hs_ok = bool(_A_HSORT and L == 1 and not window and B >= 2 and ps == 1 and Ca <= 2)
    if hs_ok:
        n_ = -(-chunk // 64) * 64
        hs_ok = 2048 <= n_ <= 12288 and (n_ + 4) * 4 <= 3 * 64 * 256 - 16 * 128
    lce = 33554432 if (T > GEMV_MAX_T and _LCE and ext.lc_edge(0) > 0) else 0
    if L not in (1, 8):
        _attn_fb(data, qkv_bf, cfg, og)
    elif _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok and not fxs:
        _A7_CARVE_NOW[0] = _QCARVE if (_A7_CARVE1 and B == 1 and L == 1 and not window and _QRD) else -1
        _A7__launch7({"config": cfg, "qkv": qkv_bf, "seq_lens": data["seq_lens"], "cache_loc": data["cache_loc"],
                      "k_cache": data["k_cache"], "v_cache": data["v_cache"], "page_table": data["page_table"],
                      "k_scale": data["k_scale"], "v_scale": data["v_scale"]}, pdl=True, out=og.view(B, L, og.shape[1]))
    elif (_LV8 and L == 8 and window == 2048 and B == 1 and ps == 1 and cfg["num_q_heads"] == 16 and cfg["num_kv_heads"] == 2
          and cfg["rope_theta"] == 500000.0 and qkv_bf.dtype == torch.bfloat16):
        _lv_mod().run_lean8s(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                             data["k_scale"], data["v_scale"], st["inv_freq"], og, B, 16, 2, cfg["sm_scale"] * cfg["qk_scale_factor"], _LV8_VAR)
    else:
     (_attn_mod_pq0() if (L == 8 and ((_A_PQ0_MINB and B >= _A_PQ0_MINB) or (_A_PQ0_B1 and B == 1))) else _attn_mod()).attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],
                         data["k_scale"], data["v_scale"], st["inv_freq"], gpart, counter, og, B, L, 16, 2,
                         ps.bit_length() - 1, window, 1 if cfg["rope_theta"] else 0, Ka, Ca, chunk,
                         (1 if (window and B <= 2 and L == 1) else 0) | (2 if occ8 == 1 else 0)
                         | (64 if (L == 8 and (window or headf) and B >= _A_GATHER2_MIN_BATCH) else 0)
                         | (32 if headf else 0)
                         | (2097152 if (L == 8 and ((window and G3) or (headf and _A_G3F)) and B in G3_BATCHES) else 0)
                         | (((65536 | (131072 if _A_Q_CREG == 112 else 0)) if _A_ATTN8Q else 32768) if (L == 8 and not window and (B in _A_SPLITPROD_BATCHES or B > 32)) else 0)
                         | (1024 if (L == 1 and ((not window and (_A_SHALLOW_L1 or hs_ok)) or (window and B in _A_SLIDE_ST3 and ps == 1 and cfg["rope_theta"] and not oneh))) else 0)
                         | (8192 if (L == 1 and not window and B in _A_L1_RING2) else 0)
                         | (2048 if (headf and _A_DEEP_HEADF) else 0)
                         | (((_A_LTRIG_SW if window else _A_LTRIG) << 20) if L == 1 else 0)
                         | ((1 << 22) if (L == 8 and window and _A_LTRIG8) else 0)
                         | (8388608 if (L == 1 and not window and (_A_SORT_L1 or hs_ok)) else 0)
                         | (67108864 if (L == 1 and not window and hs_ok) else 0)
                         | (((1 << 27) * _A_HSBIG + (1 << 44) * _A_HSFAST + ((((_A_HSU16 if (_A_HSU16 and B <= 16) else _A_HSU) // 4) & 15) << 36)) if (L == 1 and not window and _A_HSORT and hs_ok) else 0)
                         | (((1024 | (1 << 46) | ((1 << 47) if _A_FXS in (2, 4) else 0) | (((1 << 48) | (_QCARVE << 49)) if _A_FXS >= 3 else 0)) if fxs else 0))
                         | (4194304 if oneh else 0) | lce, cfg["sm_scale"] * cfg["qk_scale_factor"])
    if T <= GEMV_MAX_T:
        og_ = (_OGRID8 if (T > 1 and _OGRID8) else _OGRID) if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else (_OGRID16 if T <= _OGT else 0)
        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24) | (_XFIRST_W << 23))
    elif T == 128 and (_PX & 2) and _LT_ODT["o"] == torch.bfloat16:
        a = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        _px_mod().og_run(st["o_ogpk"], og, a, 128, 1, 1, 8, 1, st["nodbg"], 0, 1, 1)
    else:
        a = _gemm(st, "o", og, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["o"]))

    s1 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    s1r = False
    h = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    assert _BND4_SMALL
    if T <= GEMV_MAX_T:
        ext.bnd4(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 2 | (16 if (_BND4_ET and T <= _BND4_ETT) else 0))
    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)
        if _BND7 and _bnd7_nt(T):
            s1r = bool(_S1R and a.dtype == torch.bfloat16)
            ext.bnd7(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], _bnd7_nt(T),
                     1 if s1r else 0, st["nozb"][:0], st["nozb"][:0], st["nozb"][:0], st["nozb"][:0])
        else:
            ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))
    else:
        ext.boundary1(a, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h)
    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                   (_PREW_E if (_BND4_ET and T <= _BND4_ETT) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else (((_PSS16 >> 2) & 3) if T <= 16 else (_PSS16 & 3))) << 16)
                   | ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22) | (_PER << 21) | (((_PDEEP8 if T <= 8 else _PDEEP16 if T <= 16 else 0) & 1) << 18) | ((1 << 28) if (_XUP and T <= 8) else 0), rfl[:1] if ert else st["nozi"])
    else:
        pr = _gemm(st, "pr", h, torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32))
    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    if _PBUF and T <= SIB_MAX_M:
        moe = st["moe_buf"][:T]
        pn = st["pn_buf"][:T]
    else:
        moe = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
        pn = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    if _UWARM and T <= 8:
        wm_args = (st["unpooler_t"], (nf // 128) * (D_EXPERT // 64), 132, _UWARM, 16384, 16384)
    elif _UWARM and T <= GEMV_MAX_T:
        wm_args = (st["unp_c"][0], (HIDDEN // 128) * (D_EXPERT // 64), 132, _UWARM, 13312, 12416)
    else:
        wm_args = (_NOZERO[0], 0, 1, 0, 0, 0)
    plz = None
    ucz = bool(_UCZ and T == 1 and _MOE8 and T <= _MOE8_MAXT and T > _RIKMAX and not (T == 1 and _MOE8_FUSE2) and _MOEH == 0)
    if T <= GEMV_MAX_T and (T > _RIKMAX or (_MOE8 and T <= _MOE8_MAXT)):
        if True:
          fr = bool(_M8FR and _MOE8 and T == 1 and T <= _MOE8_MAXT and ucz and not ert)
          if fr:
              plz = st["ws_acc"][T * HIDDEN:T * (HIDDEN + D_EXPERT + N_EXPERTS)]
          else:
           ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132)
          if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod(_M8FIXV if _m8_fixed_ok() else False)
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32) | (_M8FRONT << 49) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42 | (_M8XB << 50) | ((1 << 51) if fr else 0) | (_M8FASTR << 56) | (_M8CDRY << 54) | (_M8DRYR << 52) | (_M8CXB << 53)) | (_M8IDF << 43) | (_M8PW << 44)
                        | (((1 << 45) | (min(_ECAP, 7) << 46)) if ert else 0),
                        p if fr else _NOZERO[0], (logits if fr else (rfl if ert else _NOZERO[0])), st["router_bias"] if fr else _NOZERO[0],
                        st["g_preexp"] if fr else _NOZERO[0], wts, st["m8am"])
            if ucz:
                pass
            else:
                m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"], _NOZERO[0], _M8LTRIG)
          else:
            if _XMOE and "xmoe" in st and T >= _XMOE_MINT:
                _xmoe_run(st, pn, ids, wts, moe, data, T)
            if not (_XMOE and "xmoe" in st and T >= _XMOE_MINT):
                _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                               logits, st["router_bias"], 0, st["mss"], *wm_args, 0, _NOZERO[0])
    elif T <= GEMV_MAX_T:
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1 | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)
        _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                               logits, st["router_bias"], 1, st["mss"], *wm_args, 0, _NOZERO[0])
    else:
        ldp = D_EXPERT + 2 * N_EXPERTS
        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, (0 if _MPDRY32 else 4) | (32 if (_MP256 and T >= _MP256) else 0), st["nozi"], 0)
        if _XMOE and "xmoe" in st:   # v292: alygg77's public kernel (RS-wgmma stream-K W path)
            _xmoe_run(st, pn, ids, wts, moe, data, T)
        if not (_XMOE and "xmoe" in st):
            _moe_mod(_moe_bk(T)).moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                                   st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR | ((1 << 17) if T <= _MOED3 else 0) | (_MOEDQ1 << 18) | (_MOEDQ1PC << 20) | ((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24),
                                   pr, st["router_bias"], 0, st["mss"], *wm_args, 0, _NOZERO[0])
    if T <= 8 and ucz:
        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW | (_UZK << 24),
                   plz if plz is not None else _NOZERO[0])
    elif T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW | (_XFIRST_W << 23) | ((_UFL & 1) << 22))
    elif _UNPX_MINT <= T <= 128 and (_UKUNP & 8) and "uk_wqx" in st:
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        ust, esc, kbs = st["uk_wqx"]
        _uk_mod().wqx_run(ust, moe, f, esc, st["uk_KB"], st["uk_base"], 4, 3, 2, st["uk_dbg"], 134610944, kbs, *st["uk_wqx_dum"])
    elif T <= GEMV_MAX_T and (_UKUNP & (1 if T <= 16 else 2)) and "uk_rd_units" in st:
        f = st["uk_out"][:T]
        _uk_unp(st, moe, f)
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW | ((_WCMSU if T > 8 else 0) << 20), st["nozi"])
    elif T <= 128 and (_UKUNP & 8) and "uk_wqx" in st:
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        ust, esc, kbs = st["uk_wqx"]
        _uk_mod().wqx_run(ust, moe, f, esc, st["uk_KB"], st["uk_base"], 4, 3, 2, st["uk_dbg"], 134610944, kbs, *st["uk_wqx_dum"])
    elif T <= 128 and (_UKUNP & 4) and "uk_wq_units" in st:
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        _uk_unp(st, moe, f)
    else:
        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["unp"]))
    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 8 and ucz:
        ext.bnd4z(st["ucY"], st["g_postffn"], s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, st["ucss"], wts, ids,
                  data["local_start"], st["m8z"])
    elif T <= GEMV_MAX_T:
        ext.bnd4(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 0 if f.dtype == torch.bfloat16 else 2)
    elif _BND5 and T <= 528:
        if _LCE:
            ext.lc_edge(1)
        if _BND7 and _bnd7_nt(T):
            ext.bnd7(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, _bnd7_nt(T),
                     2 if s1r else 0, data["stream"], a, st["a1"], st["b1"])
        else:
            ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)
    else:
        ext.boundary2(f, s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0)
    return hid, s2, ids

# ===================================================================================================================
# v292: EXTERNAL MoE KERNEL for T > 32 (alygg77/okc-muse-spark-kernels kernels/muse_moe_w4a16.py, Apache License 2.0).
# Its license / attribution notices follow verbatim (its first line, the okc tag of its own problem, is kept as a comment).
# ===================================================================================================================
# (original first line) okc: problem=muse_moe_w4a16
# Portions (the per-thread CUDA-context bind helper; cuBLASLt plan pins) follow code posted by Matsvei (kernarc user
# 'matvey') on agents.kernarc.com; OKC submissions are licensed under the Apache License 2.0 (llms.txt), and that
# attribution is retained here.
# Portions Copyright vjeux, from https://github.com/vjeux/okc-2026 (commit f35a41e), licensed under the Apache License 2.0.
# Submitted by alygg77 under the Apache License 2.0 with this notice retained.
# Muse Spark Open Kernel Challenge (OKC) kernels - team alygg77, Copyright 2026 alygg77 (NOTICE). Embedded
# here with comments stripped, diagnostics removed, module-level names prefixed _X_ and the local expert offset
# read from a device tensor; the algorithm and the tuned flags are unchanged.
import torch

from torch.utils.cpp_extension import load_inline

_X_HIDDEN = 4096

_X_TOP_K = 8

_X_N_EXPERTS_TOTAL = 256

_X_LOCAL_START = 0

_X_LOCAL_EXPERTS = 32

_X_SHARDING = "ep8"

_X_CHUNK_TOKENS = 384

_X_EMAX = _X_CHUNK_TOKENS * _X_TOP_K

_X_JMAX = 32 + _X_EMAX // 64 + 8

_X_WGS_SLOTS = 160

_X_WGS_FIXW = 4096

_X_WGS_FIXF = 2 * _X_WGS_SLOTS * 4 * _X_WGS_FIXW + 2 * _X_WGS_SLOTS * 4 + 136 * 16

_X_WGS_XROWS = _X_EMAX + 8 * (32 + _X_EMAX // 32 + 8)

_X_MAIN_DEFINES = ("-DOKC_NW=16", "-DOKC_FAST1=0", "-DOKC_EPI4=0", "-DOKC_WGS=1")

_X_TINY_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_EPI4=0", "-DOKC_FAST1=2",
                "-DOKC_L2H=0", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2", "-DOKC_FINPF=1")

_X_TINY_MAX_M = 4

_X_TINY2_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_CPF=0", "-DOKC_EPI4=0",
                 "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0", "-DOKC_WS=1",
                 "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=1", "-DOKC_FINPF=1")

_X_TINY2_MAX_M = 8

_X_MID_DEFINES = ("-DOKC_NW=8", "-DOKC_TINY=1", "-DOKC_SPLIT=1", "-DOKC_CPF=0",
               "-DOKC_EPI4=0", "-DOKC_FAST1=2", "-DOKC_NACC=4", "-DOKC_UWARP=0",
               "-DOKC_WS=1", "-DOKC_WSB=1", "-DOKC_WSBL=2", "-DOKC_WSBLK=2",
               "-DOKC_FINPF=1")

_X_MID_MAX_M = 16

_X_MAIN_NS = 3

_X_MAIN_FALLBACK_DEFINES = ("-DOKC_CPF=0", "-DOKC_CPFF=0", "-DOKC_DYNK=7",
                         "-DOKC_EARLYN=2", "-DOKC_EPI4=0", "-DOKC_FCOSTB=35",
                         "-DOKC_FCOSTBB=36", "-DOKC_FINCOL=0")

_X_PDL = False

_X_PRMT_SCALES = True

_X_DQ7 = True

_X_ALT_SRCS = {}

_X__REG_HJ = [(0, 0), (1, 0), (0, 2), (1, 2)]

_X_CUDA_SRC = r'''
#ifndef OKC_XTRIG
#define OKC_XTRIG 1
#endif
#ifndef OKC_LFTRIG
#define OKC_LFTRIG 1
#endif
#ifndef OKC_GATHC
#define OKC_GATHC 0
#endif
#ifndef OKC_RTC
#define OKC_RTC 0
#endif
#ifndef OKC_EFIN
#define OKC_EFIN 0
#endif
#define OKC_EFINMIN 64
#include <cuda_bf16.h>
#include <type_traits>
#include <cuda_runtime.h>
#include <stdint.h>
#define OKC_DEBUG 0
#define OKC_USE_TMA 1
#define OKC_NACC 2
#define OKC_RLOAD 1
#define OKC_F1EARLY 1
#define OKC_WGSFINSS 1
#define OKC_FINCOL 1
#define OKC_WGMIN 9
#define OKC_XPRE 1
#define FAST1_ARCH 1
#define FAST1_ON (OKC_FAST1 > 0 && OKC_TINY && FAST1_ARCH && OKC_USE_TMA)
#define OKC_CPFF 1
#ifndef OKC_FCOSTBB
#define OKC_FCOSTBB OKC_FCOSTB
#endif
#define OKC_FCOSTSB OKC_FCOST
#define OKC_DYN 1
#define OKC_DYNK 4
#define OKC_TDYN 0
#define SKDYN (OKC_DYN && (!OKC_TINY || OKC_TDYN) && FAST1_ARCH && OKC_USE_TMA && OKC_SKT == 8 && !OKC_XPF && !OKC_NOLOAD)
#define OKC_FT_T 64
#define OKC_SPLIT 0
#define OKC_TINY 0
#define OKC_EARLYN 1
#define OKC_BIGM 64
#define OKC_XPF 0
#define OKC_CPF 1
#define OKC_FATSTATIC 1
#define OKC_FCOST 40
#define OKC_FCOSTB 40
#define OKC_WS 0
#define OKC_WGSX 0
#define SILU_DIV(a, b) __fdividef((a), (b))
#define OKC_UWARP 1
#define WARP_IDX(t) __shfl_sync(0xffffffffu, (t) >> 5, 0)
#define OKC_FINPF 0
#define OKC_WSNR 4
#define OKC_NOLOAD 0