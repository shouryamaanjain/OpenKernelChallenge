"""M8NS: moe8 ring depth knob. _M8NS = 0 (production: M8_NSLOT 3, 108 KB of weight TMA in flight per SM) or 2 (M8_NSLOT 2:
72 KB in flight; H200 qprobe: same 4.55 TB/s, flag / dependent-load latency 1.3-1.7 vs 3.1 us -> faster XCH exchanges,
unit boundaries and the end-of-grid z-red drain?). The variant builds its own moe8 module (name suffix ns2) from MOE8_SRC with
the define replaced. With --probe the variant module is prebuilt in prepare's build threads.
usage: python3 dev/patch_m8ns.py IN OUT [--probe]"""
import sys
src, out = sys.argv[1], sys.argv[2]
probe = "--probe" in sys.argv
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep('''def _moe8_mod(fixed=False):
    global _m8
    if fixed not in _m8_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8_builds[fixed] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,''',
    '''def _moe8_mod(fixed=False, ns=None):
    global _m8
    ns = _M8NS if ns is None else ns
    fk_ = (fixed, "ns%d" % ns) if ns else fixed
    if fk_ not in _m8_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8_builds[fk_] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else "") + ("ns%d" % ns if ns else ""), cpp_sources=MOE8_CPP,
                                        cuda_sources=MOE8_SRC.replace("#define M8_NSLOT 3", "#define M8_NSLOT %d" % ns) if ns else MOE8_SRC,''')
rep('''    _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]
    return _m8_builds[fixed]''', '''    if fk_ == fixed:
        _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]
    return _m8_builds[fk_]''')
rep('_M8PW = int(os.environ.get("MUSE_M8PW", "1"))', '_M8PW = int(os.environ.get("MUSE_M8PW", "1"))\n_M8NS = int(os.environ.get("MUSE_M8NS", "0"))   # moe8 ring depth variant (0: production M8_NSLOT 3)')
if probe:
    rep('''    m8 = ((lambda: _moe8_mod(_M8FIXV)),) if _m8_fixed_ok() else (_moe8_mod,)''',
        '''    m8 = ((lambda: _moe8_mod(_M8FIXV)), (lambda: _moe8_mod(_M8FIXV, 2))) if _m8_fixed_ok() else (_moe8_mod,)''')
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
