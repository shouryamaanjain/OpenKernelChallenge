#!/usr/bin/env python3
"""Layer patch M8ZS (on top of dl_m8zd_patch.py): pair-merge moe8's T = 1 W2 z partials before the red.add.

At T = 1 a cluster's units come in same-expert pairs (front mode: units 2cl, 2cl + 1), and every W2 unit of an expert
writes the same 2048 z rows per rank (W2's K split). With -DM8_ZSTASH (requires -DM8_ZDIRECT) the even unit of a
same-expert pair parks its accumulators in the idle zst area (ZST floats [0, 2048): warp * 128 + h * 64 + 16 ii + g (+8),
written and read back by the same lane), and the odd unit adds them before its red.add -> half the z red traffic
(the layer session's H200 no-reduction bound: -0.7 / -1.0 us at d1 s / f). Odd / unpaired units keep ZD's direct reds.
Knob MUSE_M8ZS (default %s; needs MUSE_M8ZD 1): separate module (suffix "zs").
usage: dl_m8zs_patch.py ZD_PATCHED_BASE OUT [--default 0|1]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
dflt = arg("--default", "0")
s = open(base).read()


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


Q = '"' * 3
a0 = s.index("MOE8_SRC = r" + Q) + len("MOE8_SRC = r" + Q)
a1 = s.index(Q, a0)
m8 = s[a0:a1]
p0 = m8.index("if (pw) {\nconstexpr int DRYU = 0;")
p1 = m8.index('return;\n}\n#endif\nasm volatile("griddepcontrol.wait;" ::: "memory");\nM8T(1);', p0)
pw = m8[p0:p1]
pw = rep1(pw, """const int nt = ztargets(dry ? DRYU : getu(kk), zt);
const int j = kk % NXB;""", """const int nt = ztargets(dry ? DRYU : getu(kk), zt);
const int j = kk % NXB;
#if defined(M8_ZSTASH) && defined(M8_ZDIRECT)
bool zs_put = false, zs_add = false;
if (!dry && nt == 1) {
const int ucur = getu(kk);
if ((kk & 1) == 0) { const int unx = getu(kk + 1); zs_put = unx != UL_END && (unx & 255) == (ucur & 255); }
else { const int upv = getu(kk - 1); zs_add = (upv & 255) == (ucur & 255); }
}
#endif""")
pw = rep1(pw, """if (c == 0 && !dry) {
float* zb = zt[0] - 4 * (lane & 15) + rb + g;
#pragma unroll
for (int ii = 0; ii < 4; ii++) { red_add_f1(zb + 16 * ii, acc[ii][0]); red_add_f1(zb + 16 * ii + 8, acc[ii][2]); }
}""", """if (c == 0 && !dry) {
float* zb = zt[0] - 4 * (lane & 15) + rb + g;
#if defined(M8_ZSTASH)
float* sb = reinterpret_cast<float*>(smem + ZST_OFF) + warp * 128 + h * 64 + g;
if (zs_put) {
#pragma unroll
for (int ii = 0; ii < 4; ii++) { sb[16 * ii] = acc[ii][0]; sb[16 * ii + 8] = acc[ii][2]; }
} else if (zs_add) {
#pragma unroll
for (int ii = 0; ii < 4; ii++) { red_add_f1(zb + 16 * ii, acc[ii][0] + sb[16 * ii]); red_add_f1(zb + 16 * ii + 8, acc[ii][2] + sb[16 * ii + 8]); }
} else
#endif
{
#pragma unroll
for (int ii = 0; ii < 4; ii++) { red_add_f1(zb + 16 * ii, acc[ii][0]); red_add_f1(zb + 16 * ii + 8, acc[ii][2]); }
}
}""")
m8 = m8[:p0] + pw + m8[p1:]
s = s[:a0] + m8 + s[a1:]
s = rep1(s, '''    fk_ = (fixed, "zd") if _M8ZD else fixed''', '''    fk_ = (fixed, "zd" + ("zs" if _M8ZS else "")) if _M8ZD else fixed''')
s = rep1(s, '''+ ("zd" if _M8ZD else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''', '''+ (("zd" + ("zs" if _M8ZS else "")) if _M8ZD else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''')
s = rep1(s, '''+ (["-DM8_ZDIRECT"] if _M8ZD else []), verbose=False)''', '''+ (["-DM8_ZDIRECT"] if _M8ZD else []) + (["-DM8_ZSTASH"] if (_M8ZD and _M8ZS) else []), verbose=False)''')
s = rep1(s, '_M8ZD = int(os.environ.get("MUSE_M8ZD", ', '_M8ZS = int(os.environ.get("MUSE_M8ZS", "%s"))\n_M8ZD = int(os.environ.get("MUSE_M8ZD", ' % dflt)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - len(open(base).read().encode())))
