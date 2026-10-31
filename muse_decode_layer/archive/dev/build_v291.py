"""v291 = v289 + M8FRONT: moe8's static unit split gives the extra units to the LOWEST cluster indices (front-loaded:
q = N / ncl, r = N % ncl, cluster cl takes q + (cl < r) units) instead of spreading them (cl * N / ncl). The highest
cluster indices are the ones launched last (as the pooler's CTAs exit, 3-4 us after the first ones at d1); with the
front-loaded split they hold the lighter share, so they no longer set the moe8 tail. Runtime: grid bit 49 (knob _M8FRONT).
usage: python dev/build_v291.py   (reads sub_v289.py, writes sub_v291.py)"""
SRC, OUT = "sub_v289.py", "sub_v291.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


# Params field + decode
rep("  int dynpct;\n", "  int dynpct;\n  int front;   // v291: front-loaded static unit split (grid bit 49)\n")
rep("  p.dynpct = (int)((grid >> 32) & 0xFF);   // grid bits 32..39: dynamic tail, percent of the units (0: off)\n",
    "  p.dynpct = (int)((grid >> 32) & 0xFF);   // grid bits 32..39: dynamic tail, percent of the units (0: off)\n"
    "  p.front = (int)((grid >> 49) & 0x1);     // grid bit 49: front-loaded static unit split (v291)\n")
# helper
rep("__device__ __forceinline__ int dyn_groups(int E, int U, int ncl, int pct) {",
    "__device__ __forceinline__ int m8_u0(int cl, int N, int ncl, int front) {   // v291: start unit of cluster cl\n"
    "  if (front) { const int q = N / ncl, r = N % ncl; return cl * q + (cl < r ? cl : r); }\n"
    "  return (int)((long)cl * N / ncl);\n"
    "}\n"
    "__device__ __forceinline__ int dyn_groups(int E, int U, int ncl, int pct) {")
# the four split sites
rep("        const int u0 = (int)((long)cl * U_ / ncl), u1 = (int)((long)(cl + 1) * U_ / ncl);",
    "        const int u0 = m8_u0(cl, U_, ncl, p.front), u1 = m8_u0(cl + 1, U_, ncl, p.front);")
rep("      const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);",
    "      const int u0 = m8_u0(cl, Us, ncl, p.front), u1 = m8_u0(cl + 1, Us, ncl, p.front);")
rep("    const int u0 = (int)((long)cl * Us / ncl), u1 = (int)((long)(cl + 1) * Us / ncl);",
    "    const int u0 = m8_u0(cl, Us, ncl, p.front), u1 = m8_u0(cl + 1, Us, ncl, p.front);", 2)
# python knob + grid bit at every moe8_run call
rep("_M8DYN = 0   # moe8: percent of the quad groups claimed dynamically (0: off)\n",
    "_M8DYN = 0   # moe8: percent of the quad groups claimed dynamically (0: off)\n"
    "_M8FRONT = int(os.environ.get(\"MUSE_M8FRONT\", \"1\"))   # v291: moe8 front-loaded static unit split (late clusters lighter)\n")
n = s.count("(_M8DYN << 32)")
assert n >= 3, n
s = s.replace("(_M8DYN << 32)", "(_M8DYN << 32) | (_M8FRONT << 49)")
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "grid sites", n)
