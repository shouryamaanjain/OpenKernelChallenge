#!/usr/bin/env python3
"""Layer patch M8ZD: moe8's W2 z-partials at T = 1 go straight from the mma accumulators to red.add (no smem staging).

H100 per-stage clock64 stamps with L2-resident weights (the H200's consumer-bound regime): W13 stages 1.01 us apart
(wait 0.09 + proc 0.83), W2 stages 1.23 us apart: proc 0.79 + 0.19 us of z red phase (stage_z: 16 STS + syncwarp, then
an LDS + red.add.v4 loop over MAXT / 2 predicated blocks). At T = 1 only token column 0 of the m16n8k16 C fragment is
real: lanes with (lane & 3) == 0 hold rows g / g + 8 of each record (c0 / c2). With -DM8_ZDIRECT, nt == 1 stages
release the ring slot right after the MMAs and those 8 lanes issue 8 scalar red.add.f32 each (8 consecutive floats per
instruction = one 32-B sector, the same sectors as the v4 path). Same additions into the same z rows.
Knob MUSE_M8ZD (default %s): builds moe8 as a separate module (name suffix "zd") with -DM8_ZDIRECT.
usage: dl_m8zd_patch.py BASE OUT [--default 0|1]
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
m8 = rep1(m8, """__device__ __forceinline__ void red_add_if(float* a, float v, bool pr) {""",
          """__device__ __forceinline__ void red_add_f1(float* a, float v) {
asm volatile("red.global.add.f32 [%0], %1;" :: "l"(a), "f"(v) : "memory");
}
__device__ __forceinline__ void red_add_if(float* a, float v, bool pr) {""")
# the production (pre-warm) path only: the W2 stage epilogue
p0 = m8.index("if (pw) {\nconstexpr int DRYU = 0;")
p1 = m8.index('return;\n}\n#endif\nasm volatile("griddepcontrol.wait;" ::: "memory");\nM8T(1);', p0)
pw = m8[p0:p1]
old = """__syncwarp();
stage_z(zst, acc, g, c, nt);
__syncwarp();
if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
for (int i = 0; i < MAXT / 2; i++) {
const int idx = lane + 32 * i;
if (idx < 16 * nt) {
const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
if (!dry) red_add_v4(zt[i] + rb, v);
}
}"""
new = """#ifdef M8_ZDIRECT
if (nt == 1) {
__syncwarp();
if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);
const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
if (c == 0 && !dry) {
float* zb = zt[0] - 4 * (lane & 15) + rb + g;
#pragma unroll
for (int ii = 0; ii < 4; ii++) { red_add_f1(zb + 16 * ii, acc[ii][0]); red_add_f1(zb + 16 * ii + 8, acc[ii][2]); }
}
} else
#endif
{
""" + old + """
}"""
pw = rep1(pw, old, new)
m8 = m8[:p0] + pw + m8[p1:]
s = s[:a0] + m8 + s[a1:]
# separate module per variant (ptxas schedules differ): name suffix + define, cache keyed by (fixed, zd)
s = rep1(s, '''def _moe8_mod(fixed=False):
    global _m8
    if fixed not in _m8_builds:''', '''def _moe8_mod(fixed=False):
    global _m8
    fk_ = (fixed, "zd") if _M8ZD else fixed
    if fk_ not in _m8_builds:''')
s = rep1(s, '''    _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]
    return _m8_builds[fixed]''', '''    _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fk_]
    return _m8_builds[fk_]''')
s = rep1(s, '''        _m8_builds[fixed] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''',
         '''        _m8_builds[fk_] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else "") + ("zd" if _M8ZD else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''')
s = rep1(s, '''extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else []), verbose=False)''',
         '''extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else []) + (["-DM8_ZDIRECT"] if _M8ZD else []), verbose=False)''')
s = rep1(s, '_M8PW = int(os.environ.get("MUSE_M8PW", "1"))', '_M8PW = int(os.environ.get("MUSE_M8PW", "1"))\n_M8ZD = int(os.environ.get("MUSE_M8ZD", "%s"))' % dflt)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (%+d)" % (len(s.encode()) - len(open(base).read().encode())))
