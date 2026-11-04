#!/usr/bin/env python3
"""Layer patch on top of final55: wgemmc XN for T 9..16 (TN 16, ring 10) and T 25..32 (TN 32, ring 6).

XN = the MS (mma.sync, x in the ring slot) consumer with XM's fixes: ct_decode_s (ld.shared), independent FP32
accumulator sets per k16 step (4 at TN 16, 2 at TN 32; no dependent HMMA chains), and each warp releases its own
slot right after its HMMAs. Template value XM = 3 on the MS path, prew bit 19, knob MUSE_XNC (default 0).
usage: dl_xn_patch.py BASE OUT [--rename SUFFIX] [--default 0|1]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
rename = sys.argv[sys.argv.index("--rename") + 1] if "--rename" in sys.argv else None
dflt = sys.argv[sys.argv.index("--default") + 1] if "--default" in sys.argv else "0"
rel = sys.argv[sys.argv.index("--rel") + 1] if "--rel" in sys.argv else "L"
XN_REL = {
    # own slot right after the HMMAs (racy: ptxas may issue the arrive before the x ldmatrix reads complete)
    "O": "if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]));",
    # own slot, but the arrive address depends on the last HMMA result (runtime zero from prew bit 31)
    "H": "const uint32_t dep = __float_as_uint(dn[NX - 1][TN / 2 - 1]) & ((uint32_t)prew >> 31); if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]) + dep);",
    # previous unit's slot (the MS path's pattern); the segment end releases the last one
    "D": "if (ii > i0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));",
    # own slot; the arrive address depends on one register of every ldmatrix and on decoded A words (all 4 LDS),
    # times a runtime zero (prew bit 31 is never set), so ptxas must wait for every smem read of the unit first
    "L": "if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]) + (xd & ((uint32_t)prew >> 31)));",
}[rel]
s = open(base).read()
a0 = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
a1 = s.index('"""', a0)
cu = s[a0:a1]


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


cu = rep1(cu, 'static_assert(!XM || (XU && TN == 8 && !MS), "XM: TN 8 with the resident x range");',
          'static_assert(!XM || (XM == 3 ? MS && !XU : XU && TN == 8 && !MS), "XM");\n'
          'constexpr int NX = TN > 16 ? 2 : 4;\nfloat dn[XM == 3 ? NX : 1][TN / 2];\n#pragma unroll\n'
          'for (int s = 0; s < NX * (XM == 3); s++)\n#pragma unroll\nfor (int j = 0; j < TN / 2; j++) dn[s][j] = 0.f;')
cu = rep1(cu, """auto xm_sum = [&]() {
#pragma unroll
for (int j = 0; j < 4; j++) { d[j] = (dk[0][j] + dk[1][j]) + (dk[2][j] + dk[3][j]); dk[0][j] = 0.f; dk[1][j] = 0.f; dk[2][j] = 0.f; dk[3][j] = 0.f; }
};""", """auto xm_sum = [&]() {
if constexpr (XM == 3) {
#pragma unroll
for (int j = 0; j < TN / 2; j++) {
if constexpr (NX == 4) d[j] = (dn[0][j] + dn[1][j]) + (dn[2][j] + dn[3][j]); else d[j] = dn[0][j] + dn[1][j];
#pragma unroll
for (int s = 0; s < NX; s++) dn[s][j] = 0.f;
}
} else {
#pragma unroll
for (int j = 0; j < 4; j++) { d[j] = (dk[0][j] + dk[1][j]) + (dk[2][j] + dk[3][j]); dk[0][j] = 0.f; dk[1][j] = 0.f; dk[2][j] = 0.f; dk[3][j] = 0.f; }
}
};""")
cu = rep1(cu, """const int mi = lane >> 3, rr = lane & 7;
#pragma unroll
for (int k = 0; k < 4; k++) {
const uint4 a = make_uint4(A[k][0], A[k][1], A[k][2], A[k][3]);""", """const int mi = lane >> 3, rr = lane & 7;
uint32_t xd = A[0][0] ^ A[3][3];
#pragma unroll
for (int k = 0; k < 4; k++) {
const uint4 a = make_uint4(A[k][0], A[k][1], A[k][2], A[k][3]);""")
cu = rep1(cu, """: "=r"(q0), "=r"(q1), "=r"(q2), "=r"(q3) : "r"(b0 + tok * 128 + ((ch ^ (tok & 7)) << 4)));
mma16816(&d[j * 4], a, q0, q1);""", """: "=r"(q0), "=r"(q1), "=r"(q2), "=r"(q3) : "r"(b0 + tok * 128 + ((ch ^ (tok & 7)) << 4)));
if constexpr (XM == 3) xd ^= q0;
mma16816(&d[j * 4], a, q0, q1);""")
cu = rep1(cu, """mma16816(&d[j * 4], a, q0, q1);
if (j + 1 < TN / 8) mma16816(&d[(j + 1) * 4], a, q2, q3);
}
}
__syncwarp();
if (ii > i0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));""", """if constexpr (XM == 3) {
mma16816(&dn[k % NX][j * 4], a, q0, q1);
if (j + 1 < TN / 8) mma16816(&dn[k % NX][(j + 1) * 4], a, q2, q3);
} else {
mma16816(&d[j * 4], a, q0, q1);
if (j + 1 < TN / 8) mma16816(&d[(j + 1) * 4], a, q2, q3);
}
}
}
__syncwarp();
if constexpr (XM == 3) { XN_REL }
else if (ii > i0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));""".replace("XN_REL", XN_REL))
if rel == "D":
    cu = rep1(cu, """if constexpr (XM) {
} else if constexpr (!MS) {""", """if constexpr (XM == 3) {
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else if constexpr (XM) {
} else if constexpr (!MS) {""")
cu = rep1(cu, "else if (TN == 16 && ((prew >> 20) & 1)) wgemmc_launch<16, 10, true>(",
          "else if (TN == 16 && ((prew >> 19) & 1)) wgemmc_launch<16, 10, true, false, 3>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);\n"
          "else if (TN == 32 && ((prew >> 19) & 1)) wgemmc_launch<32, 6, true, false, 3>(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);\n"
          "else if (TN == 16 && ((prew >> 20) & 1)) wgemmc_launch<16, 10, true>(")
s = s[:a0] + cu + s[a1:]
s = rep1(s, '_XMC = int(os.environ.get("MUSE_XMC", "1"))\n', '_XMC = int(os.environ.get("MUSE_XMC", "1"))\n_XNC = int(os.environ.get("MUSE_XNC", "%s"))\n' % dflt)
s = rep1(s, "| (((_XMC & 3) << 29) if (_XMC and _XUP and T <= 8) else 0), rfl[:1] if ert else st[\"nozi\"])",
         "| (((_XMC & 3) << 29) if (_XMC and _XUP and T <= 8) else 0) | ((1 << 19) if (_XNC and (8 < T <= 16 or T > 24)) else 0), rfl[:1] if ert else st[\"nozi\"])")
if rename:
    s = rep1(s, 'load_inline("muse_layer_v384", ', 'load_inline("muse_layer_v384%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (+%d)" % (len(s.encode()) - len(open(base).read().encode())))
