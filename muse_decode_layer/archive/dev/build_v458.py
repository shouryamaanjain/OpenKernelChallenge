"""v458 EPIPK: port of the moe session's H200-validated EPIPK + EPIRCP (muse_moe_w4a16 tools/patch_epipk.py, their H200
d32 +0.9 / v16 +0.3 / v32 +0.5%) into our embedded external WGS kernel, as a RUNTIME switch (Params.epipk from
okc_set_epipk) so one module serves an in-job A/B: phase-A SwiGLU stores as bf16 pairs (one shfl.xor 4 + one 4-byte store
per lane: full 32-B sectors) and silu's 1 / (1 + e) by an integer seed + 3 Newton steps instead of MUFU.RCP.
Knob _XEPIPK.  usage: python dev/build_v458.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("""int lfin;
int ytok;
unsigned long long wgsPA, wgsPB;
};""", """int lfin;
int ytok;
unsigned long long wgsPA, wgsPB;
int epipk;   // v458 EPIPK + EPIRCP (moe session's tools/patch_epipk.py, runtime-gated)
};""")
rep("""const float gsc = p.gsA[e] * TWO62;
__nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = nt * 8 + 2 * t + h;
if (tk < cnt) {
const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
__float2bfloat16(probe_q(v)));
}
}
} else {""", """const float gsc = p.gsA[e] * TWO62;
if (p.epipk) {   // v458 EPIPK: bf16 pairs, one 4-byte store per lane (the warp writes the n-tile's 128-B block at once)
float v[2];
#pragma unroll
for (int h = 0; h < 2; ++h) {
const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
const float dd = 1.f + fminf(__expf(-gt), 1.2676506e30f);   // EPIRCP: 1 / (1 + e) by seed + 3 Newton steps
float r = __int_as_float(0x7EF311C3 - __float_as_int(dd));
r = r * fmaf(-dd, r, 2.f);
r = r * fmaf(-dd, r, 2.f);
r = r * fmaf(-dd, r, 2.f);
v[h] = probe_q(gt * r * up);
}
const bool odd = (g & 1) != 0;
const float o = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
const int tk = nt * 8 + 2 * t + (odd ? 1 : 0);
if (tk < cnt) {
const int c0 = col & ~1;
__nv_bfloat162 pr = odd ? __floats2bfloat162_rn(o, v[1]) : __floats2bfloat162_rn(v[0], o);
uint32_t* dst = reinterpret_cast<uint32_t*>(p.xB + (size_t)S.jrow[j] * HD +
(size_t)((((c0 >> 8) * ntt + (tk >> 3)) * 32 + ((c0 & 255) >> 3)) * 64 + (tk & 7) * 8 + (c0 & 7)));
asm volatile("st.global.L2::cache_hint.b32 [%0], %1, %2;\\n" ::"l"(dst), "r"(*reinterpret_cast<uint32_t*>(&pr)),
"l"(0x14F0000000000000ull) : "memory");
}
} else {
__nv_bfloat16* xb = p.xB + (size_t)S.jrow[j] * HD + (col & 7);
#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = nt * 8 + 2 * t + h;
if (tk < cnt) {
const float gt = d4[h] * gsc, up = d4[2 + h] * gsc;
const float v = SILU_DIV(gt, 1.f + __expf(-gt)) * up;
st_keep_bf16(xb + (size_t)((((col >> 8) * ntt + (tk >> 3)) * 32 + ((col & 255) >> 3)) * 64 + (tk & 7) * 8),
__float2bfloat16(probe_q(v)));
}
}
}
} else {""")
rep("void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }",
    "void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }\nstatic int g_okc_epipk = 0;   // v458\nvoid okc_set_epipk(int64_t v) { g_okc_epipk = (int)v; }")
rep("p.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;", "p.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;\np.epipk = g_okc_epipk;")
rep("void okc_set_costs(int64_t pa, int64_t pb);\n'''", "void okc_set_costs(int64_t pa, int64_t pb);\nvoid okc_set_epipk(int64_t v);\n'''")
rep('functions=["okc_run", "okc_set_pdl", "okc_fin", "okc_set_ytok", "okc_set_costs"],', 'functions=["okc_run", "okc_set_pdl", "okc_fin", "okc_set_ytok", "okc_set_costs", "okc_set_epipk"],')
rep("    xe.okc_set_ytok(1 if (_YTOK and _XLFIN) else 0)\n", "    xe.okc_set_ytok(1 if (_YTOK and _XLFIN) else 0)\n    xe.okc_set_epipk(1 if _XEPIPK else 0)   # v458\n")
rep('_ERT = int(os.environ.get("MUSE_ERT", "0"))', '_ERT = int(os.environ.get("MUSE_ERT", "0"))\n_XEPIPK = int(os.environ.get("MUSE_XEPIPK", "0"))   # v458: moe session EPIPK + EPIRCP (runtime switch)')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
