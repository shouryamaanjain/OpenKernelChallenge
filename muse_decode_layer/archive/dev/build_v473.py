"""v473 RWARM: port of the moe session's tools/patch_rwarm.py as a RUNTIME switch (Params.rwarm via okc_set_rwarm): the
external WGS kernel's x producer runs a dry wgs_ranges (0 jobs) before it waits for the routing (bar 7), so the ranges'
code and cost-table constants are cached when the real call follows the routing (cold it cost ~2.3 us on the path to the
first weight TMA in their grid-80 stamps). The dry call only writes S.wcp / S.wcpB / S.wtot / S.wgr, which the real call
overwrites before the weight producer passes WS_JOIN. Knob _XRWARM. usage: python dev/build_v473.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("int epipk;   // v458 EPIPK + EPIRCP (moe session's tools/patch_epipk.py, runtime-gated)\n",
    "int epipk;   // v458 EPIPK + EPIRCP (moe session's tools/patch_epipk.py, runtime-gated)\nint rwarm;   // v473 RWARM (moe session's tools/patch_rwarm.py, runtime-gated)\n")
rep("__device__ void wgs_ranges(const Params& p, Smem& S);\n", "__device__ void wgs_ranges(const Params& p, Smem& S, int njo = -1);\n")
rep("__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S) {\nconst int nj = S.njF + S.njS;",
    "__device__ __noinline__ void wgs_ranges(const Params& p, Smem& S, int njo) {\nconst int nj = njo >= 0 ? njo : S.njF + S.njS;")
rep("""__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");""", """__device__ void wgs_xproducer(const Params& p, Smem& S, unsigned char* ring) {
if (p.rwarm) {   // v473 RWARM: a dry call (no jobs) while the routing runs: code and cost-table constants cached
if ((threadIdx.x & 31) == 0) wgs_ranges(p, S, 0);
__syncwarp();
}
asm volatile("bar.sync 7, %0;\\n" ::"n"(NT + 32) : "memory");""")
rep("void okc_set_epipk(int64_t v) { g_okc_epipk = (int)v; }", "void okc_set_epipk(int64_t v) { g_okc_epipk = (int)v; }\nstatic int g_okc_rwarm = 0;   // v473\nvoid okc_set_rwarm(int64_t v) { g_okc_rwarm = (int)v; }")
rep("p.epipk = g_okc_epipk;", "p.epipk = g_okc_epipk;\np.rwarm = g_okc_rwarm;")
rep("void okc_set_epipk(int64_t v);\n", "void okc_set_epipk(int64_t v);\nvoid okc_set_rwarm(int64_t v);\n")
rep('"okc_set_costs", "okc_set_epipk"', '"okc_set_costs", "okc_set_epipk", "okc_set_rwarm"')
rep("    xe.okc_set_epipk(1 if _XEPIPK else 0)   # v458\n", "    xe.okc_set_epipk(1 if _XEPIPK else 0)   # v458\n    xe.okc_set_rwarm(1 if _XRWARM else 0)   # v473\n")
i_ = s.index('_XEPIPK = int(os.environ.get("MUSE_XEPIPK", ')
j_ = s.index("\n", i_)
s = s[:j_ + 1] + '_XRWARM = int(os.environ.get("MUSE_XRWARM", "0"))   # v473: moe session RWARM (dry wgs_ranges before the routing wait)\n' + s[j_ + 1:]
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
