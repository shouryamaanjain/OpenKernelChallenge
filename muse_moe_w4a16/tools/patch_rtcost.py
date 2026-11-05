"""RTCOST: the external WGS kernel's stream-K cost tables (OKC_WGSA / OKC_WGSB: per-stage cost by n-tiles, 8 bytes per
phase) become launch parameters, selected per batch bucket by the launcher (M <= 48 / <= 96 / <= 192 / larger) and
settable from Python with okc_set_costs(bucket, packedA, packedB) (defaults: the compile-time tables). The kernel copies
them into the (PRMTSC-unused) scale LUT at entry; wgs_prefix / wgs_stage_at / wgs_cta_of read them from there. One
compiled module can then run any number of table variants (each graph captures its own launch parameters).
Hybrid file, _X_CUDA_SRC + _X_CPP_SRC + the module's function list; -DOKC_RTCOST=1 (default 0: compiles as before).
usage: python tools/patch_rtcost.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_RTCOST\n#define OKC_RTCOST 0  // tools/patch_rtcost.py\n#endif\n"
    "#if OKC_RTCOST && !OKC_PRMTSC  // (the scale LUT is in use: compile-time tables)\n#undef OKC_RTCOST\n#define OKC_RTCOST 0\n#endif")
rep("""  unsigned long long* dbg;
};""", """  unsigned long long* dbg;
  unsigned long long wgsPA, wgsPB;  // RTCOST: this launch's stream-K cost tables (packed bytes, n-tiles 1..8)
};""")
rep("""__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}""", """__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
  return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#if OKC_RTCOST
// RTCOST: the launch's tables, copied into lut[252..255] at kernel entry
#define WGS_COST(S_, pb_, cnt_) ((int)((reinterpret_cast<const unsigned long long*>((S_).lut + 252)[(pb_)] >> (8 * ((((cnt_) + 7) >> 3) - 1))) & 255ull))
#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif""")
rep("""    acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
    accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;""", """    acc += (uint32_t)WGS_COST(S, 0, S.jC[j]) << 9;
    accB += (uint32_t)WGS_COST(S, 1, S.jC[j]) << 8;""")
rep("""  const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);""", """  const uint32_t cs = (uint32_t)WGS_COST(S, pb, S.jC[lo]);""")
rep("""(uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);""",
    """(uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)WGS_COST(S, pb, S.jC[j]);""")
# kernel entry: the tables into the LUT (before routing; the ranges are computed after it)
rep("""    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;""", """    S.preissuedB = 0;
    S.xbuf_ptr = xbuf;
#if OKC_RTCOST
    reinterpret_cast<unsigned long long*>(S.lut + 252)[0] = p.wgsPA;
    reinterpret_cast<unsigned long long*>(S.lut + 252)[1] = p.wgsPB;
#endif""")
# launcher: per-bucket tables
rep("""void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }""", """void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }

// RTCOST: stream-K cost tables per batch bucket (M <= 48 / <= 96 / <= 192 / larger); defaults = the compiled tables
#if OKC_WGS
static unsigned long long g_okc_costA[4] = {okc::WGS_PA, okc::WGS_PA, okc::WGS_PA, okc::WGS_PA};
static unsigned long long g_okc_costB[4] = {okc::WGS_PB, okc::WGS_PB, okc::WGS_PB, okc::WGS_PB};
#else
static unsigned long long g_okc_costA[4] = {0, 0, 0, 0}, g_okc_costB[4] = {0, 0, 0, 0};
#endif
void okc_set_costs(int64_t bucket, int64_t pa, int64_t pbk) {
  if (bucket < 0 || bucket > 3) return;
  g_okc_costA[bucket] = (unsigned long long)pa;
  g_okc_costB[bucket] = (unsigned long long)pbk;
}
static inline int okc_cost_bucket(int64_t M) { return M <= 48 ? 0 : M <= 96 ? 1 : M <= 192 ? 2 : 3; }""")
rep("""  p.zero = 0;
  p.x = (const __nv_bfloat16*)x.data_ptr();""", """  p.zero = 0;
  p.wgsPA = g_okc_costA[okc_cost_bucket(x.size(0))];
  p.wgsPB = g_okc_costB[okc_cost_bucket(x.size(0))];
  p.x = (const __nv_bfloat16*)x.data_ptr();""")
out = full[:_a] + src + full[_b:]
# C++ declaration and the module's function list
assert out.count("void okc_set_pdl(int64_t on);\n'''") == 1
out = out.replace("void okc_set_pdl(int64_t on);\n'''", "void okc_set_pdl(int64_t on);\nvoid okc_set_costs(int64_t bucket, int64_t pa, int64_t pbk);\n'''")
assert out.count('functions=["okc_run", "okc_set_pdl"],') == 1
out = out.replace('functions=["okc_run", "okc_set_pdl"],', 'functions=["okc_run", "okc_set_pdl", "okc_set_costs"],')
# Python: per-bucket tables applied to every built module at prepare (_X_RTCOSTS: bucket -> (tableA, tableB))
old_py = """    for d in mods:
        _X__ext(d)
    torch.cuda.synchronize()"""
new_py = """    for d in mods:
        _m = _X__ext(d)
        for _b, (_ta, _tb) in _X_RTCOSTS.items():  # RTCOST: tuned stream-K cost tables per batch bucket
            if hasattr(_m, "okc_set_costs"):
                _m.okc_set_costs(_b, _X__pack8s(_ta), _X__pack8s(_tb))
    torch.cuda.synchronize()"""
assert out.count(old_py) == 1
out = out.replace(old_py, new_py)
old_def = "\ndef _X_prepare(weights):"
assert out.count(old_def) == 1
out = out.replace(old_def, """
# RTCOST: bucket (0: M <= 48, 1: <= 96, 2: <= 192, 3: larger) -> (phase-A table, phase-B table), 8 costs each (n-tiles 1..8)
_X_RTCOSTS = {}


def _X__pack8s(t):
    v = 0
    for i, c in enumerate(t):
        v |= (int(c) & 255) << (8 * i)
    return v - (1 << 64) if v >= (1 << 63) else v

""" + old_def)
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
