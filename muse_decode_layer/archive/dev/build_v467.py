"""v467 AXDEF: port of the moe session's tools/patch_axdef.py (mode 1) into our embedded external WGS kernel as a RUNTIME
switch (Params.axdef via okc_set_axdef): phase-A split shares issue their count atom.acq_rel at the share's END (after the
red.adds + a warpgroup barrier) and read the result at the deferred flush (kind 4), so the ~2 us GPU-scope round trip
overlaps the next segment's first stage. Knob _XAXDEF. usage: python dev/build_v467.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("int epipk;   // v458 EPIPK + EPIRCP (moe session's tools/patch_epipk.py, runtime-gated)\n",
    "int epipk;   // v458 EPIPK + EPIRCP (moe session's tools/patch_epipk.py, runtime-gated)\nint axdef;   // v467 AXDEF (moe session's tools/patch_axdef.py mode 1, runtime-gated)\n")
rep("struct WgsPend { int kind, u, slot, nst; };", "struct WgsPend { int kind, u, slot, nst; int aold; };   // v467: aold = AXDEF's early count result (kind 4)")
rep("""int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
if constexpr (DF) {""", """int* fc = wgs_cnt(p, PB) + pd.slot * 4 + wg;
constexpr bool DF = (OKC_WGSDFIN >> (PB ? 1 : 0)) & 1;
if (pd.kind == 4) {   // v467 AXDEF: the count was issued at the share's end
if (wt == 0) S.wglast[wg] = pd.aold + pd.nst == 16;
asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
pd.kind = 0;
if (!S.wglast[wg]) return;
} else if constexpr (DF) {""")
rep("""pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
return;""", """pd = WgsPend{(((OKC_WGSDFIN >> (PB ? 1 : 0)) & 1) && (PB ? s0 == 0 : s1 == 16)) ? 3 : 2, u, slot, s1 - s0};
if (p.axdef && !PB && pd.kind == 2 && !((OKC_WGSDFIN >> 0) & 1)) {   // v467 AXDEF: barrier (all red.adds) -> thread 0's count
asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
int aold = 0;
if (wt == 0)
asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n" : "=r"(aold) : "l"(wgs_cnt(p, PB) + slot * 4 + wg), "r"(s1 - s0) : "memory");
pd.kind = 4;
pd.aold = aold;
}
return;""")
rep("void okc_set_epipk(int64_t v) { g_okc_epipk = (int)v; }", "void okc_set_epipk(int64_t v) { g_okc_epipk = (int)v; }\nstatic int g_okc_axdef = 0;   // v467\nvoid okc_set_axdef(int64_t v) { g_okc_axdef = (int)v; }")
rep("p.epipk = g_okc_epipk;", "p.epipk = g_okc_epipk;\np.axdef = g_okc_axdef;")
rep("void okc_set_epipk(int64_t v);\n", "void okc_set_epipk(int64_t v);\nvoid okc_set_axdef(int64_t v);\n")
rep('"okc_set_costs", "okc_set_epipk"', '"okc_set_costs", "okc_set_epipk", "okc_set_axdef"')
rep("    xe.okc_set_epipk(1 if _XEPIPK else 0)   # v458\n", "    xe.okc_set_epipk(1 if _XEPIPK else 0)   # v458\n    xe.okc_set_axdef(1 if _XAXDEF else 0)   # v467\n")
i_ = s.index('_XEPIPK = int(os.environ.get("MUSE_XEPIPK", ')
j_ = s.index("\n", i_)
s = s[:j_ + 1] + '_XAXDEF = int(os.environ.get("MUSE_XAXDEF", "0"))   # v467: moe session AXDEF (phase-A split counts at the share end)\n' + s[j_ + 1:]
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
