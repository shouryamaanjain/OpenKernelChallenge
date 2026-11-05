#!/usr/bin/env python3
"""Layer patch: wgemmc XM instance (T<=8 pooler+router with the whole x range resident, XU).

XM = per-warp mma.sync m16n8k16 consumer instead of warpgroup RS wgmma: A = the same 12-bit CT decode (now via
explicit ld.shared), B = x fragments via ldmatrix from xbuf, 4 independent FP32 accumulator sets summed at each
flush, per-warp slot release right after the unit's HMMAs (empty count 8). Selected by prew bit 29 (MUSE_XMC=1);
the existing instances are unchanged (new template parameter XM defaults to false, all XM code under if constexpr).
usage: dl_xm_patch.py BASE OUT [--rename SUFFIX] [--default 0|1]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
rename = sys.argv[sys.argv.index("--rename") + 1] if "--rename" in sys.argv else None
dflt = sys.argv[sys.argv.index("--default") + 1] if "--default" in sys.argv else "0"
s = open(base).read()
a0 = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
a1 = s.index('"""', a0)
cu = s[a0:a1]


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


cu = rep1(cu, "DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {", r"""DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV void ct_decode_s(uint32_t tile, int w, int lane, uint32_t (&A)[4][4]) {
const uint4 c0 = lds128(tile + (w * 3 + 0) * 512 + lane * 16);
const uint4 c1 = lds128(tile + (w * 3 + 1) * 512 + lane * 16);
const uint4 cw = lds128(tile + (w * 3 + 2) * 512 + lane * 16);
const uint32_t b4 = lds32(tile + CT_DATA) * 0x01010101u;
const uint32_t lw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
const uint32_t cs[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
for (int s = 0; s < 4; s++) {
const uint32_t C = cs[s];
const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
A[s][0] = prmt32(lw[2 * s], h0, 0x5140); A[s][1] = prmt32(lw[2 * s], h0, 0x7362);
A[s][2] = prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = prmt32(lw[2 * s + 1], h1, 0x7362);
}
}
DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {""")
cu = rep1(cu, """template <int TN, int S, bool MS = false, bool XU = false>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(""", """template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(""")
cu = rep1(cu, """if constexpr (XU) {
const int nc1 = (xn1_ + XG - 1) / XG, nc2 = (nu - xn1_ + XG - 1) / XG;""", """if constexpr (XU && XM != 2) {
const int nc1 = (xn1_ + XG - 1) / XG, nc2 = (nu - xn1_ + XG - 1) / XG;""")
cu = rep1(cu, """PDL_WAIT();
if constexpr (XU) mbar_wait(smem_u32(xfb), 0);""", """PDL_WAIT();
if constexpr (XM == 2) {
constexpr int NXL = (48 * 64 + 255) / 256;
uint4 xv[NXL];
const int nch = nu * 64;
#pragma unroll
for (int r = 0; r < NXL; r++) {
const int idx = tid + r * 256, ii = idx >> 6, t = (idx >> 3) & 7;
xv[r] = make_uint4(0u, 0u, 0u, 0u);
if (idx < nch && t < T) xv[r] = __ldcg((const uint4*)(x + (size_t)t * K + (size_t)((u0 + ii) % KC) * 64 + (idx & 7) * 8));
}
#pragma unroll
for (int r = 0; r < NXL; r++) {
const int idx = tid + r * 256, ii = idx >> 6, t = (idx >> 3) & 7;
if (idx < nch) asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(smem_u32(xbuf) + (uint32_t)(xslot(ii) * BBYTES + t * 128 + (((idx & 7) ^ t) << 4))),
"r"(xv[r].x), "r"(xv[r].y), "r"(xv[r].z), "r"(xv[r].w) : "memory");
}
asm volatile("bar.sync 2, 256;" ::: "memory");
} else if constexpr (XU) mbar_wait(smem_u32(xfb), 0);""")
cu = rep1(cu, "mbar_init(smem_u32(&empty[i]), MS ? 8 : 2);", "mbar_init(smem_u32(&empty[i]), (MS || XM) ? 8 : 2);")
cu = rep1(cu, """auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];""", """static_assert(!XM || (XU && TN == 8 && !MS), "XM: TN 8 with the resident x range");
float dk[4][4];
#pragma unroll
for (int s = 0; s < 4; s++) { dk[s][0] = 0.f; dk[s][1] = 0.f; dk[s][2] = 0.f; dk[s][3] = 0.f; }
const uint32_t xm_a = (uint32_t)((lane & 7) * 128 + (((lane >> 3) ^ (lane & 7)) << 4)), xm_b = (uint32_t)((lane & 7) * 128 + ((((lane >> 3) + 4) ^ (lane & 7)) << 4));
auto xm_sum = [&]() {
#pragma unroll
for (int j = 0; j < 4; j++) { d[j] = (dk[0][j] + dk[1][j]) + (dk[2][j] + dk[3][j]); dk[0][j] = 0.f; dk[1][j] = 0.f; dk[2][j] = 0.f; dk[3][j] = 0.f; }
};
auto flush = [&](int rb) { if constexpr (XM) xm_sum(); fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];""")
cu = rep1(cu, """const unsigned char* tp = smem + slot * STG;
ct_decode(tp, warp, lane, A);""", """const unsigned char* tp = smem + slot * STG;
if constexpr (XM) ct_decode_s(smem_u32(tp), warp, lane, A); else ct_decode(tp, warp, lane, A);""")
cu = rep1(cu, """__syncwarp();
if (ii > i0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
} else {
wg_fence();""", """__syncwarp();
if (ii > i0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
} else if constexpr (XM) {
uint32_t q[8];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(b0 + xm_a));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];" : "=r"(q[4]), "=r"(q[5]), "=r"(q[6]), "=r"(q[7]) : "r"(b0 + xm_b));
#pragma unroll
for (int k = 0; k < 4; k++) mma16816(dk[k], make_uint4(A[k][0], A[k][1], A[k][2], A[k][3]), q[2 * k], q[2 * k + 1]);
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]));
} else {
wg_fence();""")
cu = rep1(cu, """if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else {""", """if constexpr (XM) {
} else if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else {""")
cu = rep1(cu, "if ((cdr & 1) && !rsig && u >= ub && ub == last_end) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);",
          "if ((cdr & 1) && !rsig && u >= ub && ub == last_end) { if constexpr (XM) xm_sum(); fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1); }")
cu = rep1(cu, """template <int TN, int S, bool MS = false, bool XU = false>
static void wgemmc_launch(""", """template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>
static void wgemmc_launch(""")
cu = rep1(cu, "auto k = wgemmc_kernel<TN, S, MS, XU>;", "auto k = wgemmc_kernel<TN, S, MS, XU, XM>;")
cu = rep1(cu, "if (xu_) wgemmc_launch<8, 8, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);",
          "if (xu_ && ((prew >> 30) & 1)) wgemmc_launch<8, 8, false, true, 2>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);\n"
          "else if (xu_ && ((prew >> 29) & 1)) wgemmc_launch<8, 8, false, true, 1>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);\n"
          "else if (xu_) wgemmc_launch<8, 8, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);")
s = s[:a0] + cu + s[a1:]
s = rep1(s, '_XUP = int(os.environ.get("MUSE_XUP", "1"))\n', '_XUP = int(os.environ.get("MUSE_XUP", "1"))\n_XMC = int(os.environ.get("MUSE_XMC", "%s"))\n' % dflt)
s = rep1(s, "| ((1 << 28) if (_XUP and T <= 8) else 0), rfl[:1] if ert else st[\"nozi\"])",
         "| ((1 << 28) if (_XUP and T <= 8) else 0) | (((_XMC & 3) << 29) if (_XMC and _XUP and T <= 8) else 0), rfl[:1] if ert else st[\"nozi\"])")
if rename:
    s = rep1(s, 'load_inline("muse_layer_v384", ', 'load_inline("muse_layer_v384%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (+%d)" % (len(s.encode()) - len(open(base).read().encode())))
