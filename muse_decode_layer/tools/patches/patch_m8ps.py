"""M8PS: the muse_moe_w4a16 PACKSC decode (rows g / g+8 scales as one bf16x2, HMUL2 with a .H0_H0 / .H1_H1 broadcast;
bitwise = two scale2 words) ported to moe8's W13 (stage_mma) and W2 loops, under -DM8PACKSC in a separately named moe8
build (key suffix "ps"). Knob _M8PS (default 0). --probe: prebuild the ps module in prepare's build threads.
usage: python3 dev/patch_m8ps.py IN OUT [--probe] [--default 0|1]"""
import sys
src, out = sys.argv[1], sys.argv[2]
probe = "--probe" in sys.argv
dflt = sys.argv[sys.argv.index("--default") + 1] if "--default" in sys.argv else "0"
s = open(src).read()
Q = '"' * 3
a0 = s.index("MOE8_SRC = r" + Q) + len("MOE8_SRC = r" + Q)
a1 = s.index(Q, a0)
m8 = s[a0:a1]


def rep(t, old, new, cnt=1):
    n = t.count(old)
    assert n == cnt, (old[:100], n)
    return t.replace(old, new)


m8 = rep(m8, """__device__ __forceinline__ void stage_mma(""", """#ifdef M8PACKSC
__device__ __forceinline__ uint32_t scale2p(uint32_t word, int byte, uint32_t k16) {
return __byte_perm(word, 0, 0x4040u | byte | ((byte + 1) << 8)) * k16 + 0x70007000u;
}
__device__ __forceinline__ uint32_t bmul2l(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __low2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ uint32_t bmul2h(uint32_t a, uint32_t b) {
__nv_bfloat162 r = __hmul2(*reinterpret_cast<__nv_bfloat162*>(&a), __high2bfloat162(*reinterpret_cast<__nv_bfloat162*>(&b)));
return *reinterpret_cast<uint32_t*>(&r);
}
__device__ __forceinline__ void dequant_p(uint32_t q, uint32_t Sp, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
a0 = bmul2l(q & 0x81C081C0u, Sp);
a1 = bmul2h(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sp);
a2 = bmul2l(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sp);
a3 = bmul2h(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sp);
}
#endif
__device__ __forceinline__ void stage_mma(""")
# W13 (stage_mma)
m8 = rep(m8, """const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t a0, a1, a2, a3;
dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);""", """#ifdef M8PACKSC
const uint32_t Sp = scale2p(sw, jj * 2, 16u + ((uint32_t)warp >> 8));
#else
const uint32_t Sg = scale2(sw, jj * 2), Sh = scale2(sw, jj * 2 + 1);
#endif
#pragma unroll
for (int s = 0; s < 4; s++) {
uint32_t a0, a1, a2, a3;
#ifdef M8PACKSC
dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif""")
# W2 (two copies: pw path and the other path)
old_w2a = """const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);"""
new_w2a = """#ifdef M8PACKSC
const uint32_t Sp = scale2p(sw, 0, 16u + ((uint32_t)warp >> 8));
#else
const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);
#endif"""
m8 = rep(m8, old_w2a, new_w2a, 2)
old_w2b = """dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
const uint4& b = (s < 2) ? b0 : b1;"""
new_w2b = """#ifdef M8PACKSC
dequant_p(sel4(q4, s), Sp, a0, a1, a2, a3);
#else
dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
#endif
const uint4& b = (s < 2) ? b0 : b1;"""
n = m8.count(old_w2b)
assert n == 2, n
m8 = m8.replace(old_w2b, new_w2b)
s = s[:a0] + m8 + s[a1:]
# build key
s = rep(s, '''def _moe8_mod(fixed=False):
    global _m8
    if fixed not in _m8_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8_builds[fixed] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''',
         '''def _moe8_mod(fixed=False, ps=None):
    global _m8
    ps = _M8PS if ps is None else ps
    fk_ = (fixed, "ps") if ps else fixed
    if fk_ not in _m8_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8_builds[fk_] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else "") + ("ps" if ps else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''')
s = rep(s, '''extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else []), verbose=False)
    _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]
    return _m8_builds[fixed]''', '''extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else []) + (["-DM8PACKSC"] if ps else []), verbose=False)
    if fk_ == fixed:
        _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]
    return _m8_builds[fk_]''')
s = rep(s, '_M8PW = int(os.environ.get("MUSE_M8PW", "1"))', '_M8PW = int(os.environ.get("MUSE_M8PW", "1"))\n_M8PS = int(os.environ.get("MUSE_M8PS", "%s"))   # moe8 PACKSC decode (bitwise identical)' % dflt)
if probe:
    s = rep(s, '''    m8 = ((lambda: _moe8_mod(_M8FIXV)),) if _m8_fixed_ok() else (_moe8_mod,)''',
            '''    m8 = ((lambda: _moe8_mod(_M8FIXV)), (lambda: _moe8_mod(_M8FIXV, 1))) if _m8_fixed_ok() else (_moe8_mod,)''')
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
