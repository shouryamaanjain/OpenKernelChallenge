# v276 = v274 + moe8 ring depth as a knob (_M8NSLOT: 0 = the compiled-in 3 slots; 2 / 4 = extra builds with
# -DM8_NSLOT=n, prebuilt in prepare's parallel phase for the values in _M8NSLOT_PRE so an A/B probe can switch at capture
# time). Motivation: dev/mb/pdlflag.py showed streaming CTA exit spreads grow with the TMA bytes in flight (5.4 us at
# 48 KB/SM vs 19-24 us at 192 KB/SM); moe8 keeps 3 x 36 KB in flight and its d1 exit spread is 9.4 us (st274).
# usage: python build_v276.py sub_v274.py sub_v276.py
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    s = s.replace(old, new)


rep('''MOE8_SRC = r"""
#define M8_NCW 16
#define M8_NSLOT 3
#define M8_NOFUSED''', '''MOE8_SRC = r"""
#define M8_NCW 16
#ifndef M8_NSLOT
#define M8_NSLOT 3
#endif
#define M8_NOFUSED''')
rep('''def _moe8_mod(fixed=False):
    global _m8
    if fixed not in _m8_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8_builds[fixed] = load_inline("muse_layer_v274_m8" + (("f" if fixed == 1 else "f2") if fixed else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,
                                        functions=["moe8_run", "moe8c_run"],
                                        extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else []) + (["-DM8_PWC"] if fixed == 2 else []), verbose=False)
    _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]
    return _m8_builds[fixed]''', '''def _moe8_mod(fixed=False, nslot=0):
    global _m8
    key = (fixed, nslot)
    if key not in _m8_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8_builds[key] = load_inline("muse_layer_v276_m8" + (("f" if fixed == 1 else "f2") if fixed else "") + (("n%d" % nslot) if nslot else ""),
                                      cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"],
                                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + (["-DM8_FIXED"] if fixed else [])
                                      + (["-DM8_PWC"] if fixed == 2 else []) + (["-DM8_NSLOT=%d" % nslot] if nslot else []), verbose=False)
    _m8 = _m8_builds[(False, 0)] if (False, 0) in _m8_builds else _m8_builds[key]
    return _m8_builds[key]''')
rep('''_M8FIX = int(os.environ.get("MUSE_M8FIX", "1"))   # T <= 8: the M8_FIXED moe8 build when the knobs match (v219)''',
    '''_M8FIX = int(os.environ.get("MUSE_M8FIX", "1"))   # T <= 8: the M8_FIXED moe8 build when the knobs match (v219)
_M8NSLOT = int(os.environ.get("MUSE_M8NSLOT", "0"))   # v276: moe8 ring slots (0: the compiled-in 3; 2 / 4: -DM8_NSLOT builds)
_M8NSLOT_PRE = [int(v) for v in os.environ.get("MUSE_M8NSLOT_PRE", "2").split(",") if v]   # prebuilt variants (A/B probes)''')
n = s.count("_moe8_mod(_M8FIXV if _m8_fixed_ok() else False)")
assert n >= 1, n
s = s.replace("_moe8_mod(_M8FIXV if _m8_fixed_ok() else False)", "_moe8_mod(_M8FIXV if _m8_fixed_ok() else False, _M8NSLOT)")
n2 = s.count("            m8 = _moe8_mod()\n")
s = s.replace("            m8 = _moe8_mod()\n", "            m8 = _moe8_mod(False, _M8NSLOT)\n")
n3 = s.count("                m8 = _moe8_mod()\n")
s = s.replace("                m8 = _moe8_mod()\n", "                m8 = _moe8_mod(False, _M8NSLOT)\n")
print("moe8 call sites:", n, n2, n3)
rep("((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ())]",
    "((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) + tuple((lambda nn=nn: _moe8_mod(_M8FIXV, nn)) for nn in _M8NSLOT_PRE) if _MOE8 else ())]")
s = s.replace('"muse_layer_v274"', '"muse_layer_v276"').replace('"muse_layer_v274_attn"', '"muse_layer_v276_attn"')
s = s.replace('"muse_layer_v274_px"', '"muse_layer_v276_px"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
