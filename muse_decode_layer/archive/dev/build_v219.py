"""v219 = v218 + a specialized moe8 build (-DM8_FIXED: the scored T <= 8 configuration -- not fused, not hybrid, no cap,
no dynamic tail, warm 1, etma 0, ltrig 1, idf 1, pre-warm 1 -- fixed at compile time: moe8_kernel 9,056 -> 5,784 SASS
instructions; less cold code for the pre-warm / first stages). Used at the plain T <= 8 call when the runtime knobs
equal those values (knob _M8FIX, default 1); every other path keeps the general module.
usage: python build_v219.py src.py out.py [tag]"""
import re, sys
SRC, OUT = sys.argv[1:3]
TAG = sys.argv[3] if len(sys.argv) > 3 else "v219"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("moe8_kernel(const Params p) {", """moe8_kernel(const Params p_) {
#ifdef M8_FIXED
  // the layer's scored T <= 8 configuration fixed at compile time (the host uses this build only with these values)
  Params p = p_;
  p.pp = nullptr; p.lg = nullptr; p.rbias = nullptr; p.gain = nullptr; p.cap = 0; p.amax = 0; p.amask_out = nullptr;
  p.dynpct = 0; p.pool = nullptr; p.warm = 1; p.etma = 0; p.ltrig = 1; p.idf = 1; p.prew2 = 1;
#else
  const Params& p = p_;
#endif""")
m = re.search(r'\ndef _moe8_mod\(\):\n    global _m8\n    if _m8 is None:\n        os.environ\["TORCH_CUDA_ARCH_LIST"\] = "9\.0a"\n'
              r'        _m8 = load_inline\("muse_layer_(\w+?)_m8", cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=\["moe8_run", "moe8c_run"\],\n'
              r'                          extra_cuda_cflags=(\[.*?\]), verbose=False\)\n    return _m8\n', s)
assert m, "moe8_mod"
s = s[:m.start()] + ('\n_m8_builds = {}\n\n\n'
                     'def _moe8_mod(fixed=False):\n'
                     '    global _m8\n'
                     '    if fixed not in _m8_builds:\n'
                     '        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"\n'
                     f'        _m8_builds[fixed] = load_inline("muse_layer_{m.group(1)}_m8" + ("f" if fixed else ""), cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC,\n'
                     '                                        functions=["moe8_run", "moe8c_run"],\n'
                     f'                                        extra_cuda_cflags={m.group(2)} + (["-DM8_FIXED"] if fixed else []), verbose=False)\n'
                     '    _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]\n'
                     '    return _m8_builds[fixed]\n\n\n'
                     'def _m8_fixed_ok():\n'
                     '    """the runtime moe8 knobs equal the values M8_FIXED compiles in"""\n'
                     '    return bool(_M8FIX) and _M8CAP == 0 and _M8DYN == 0 and _M8WARM == 1 and _M8ETMA == 0 and _M8LTRIG == 1 and _M8IDF == 1 and _M8PW == 1\n') + s[m.end():]
rep("+ ((_moe8_mod,) if _MOE8 else ())]", "+ ((_moe8_mod, (lambda: _moe8_mod(True))) if _MOE8 else ())]")
# the plain T <= 8 call (moeprep then moe8): the specialized build
old = """          if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32) | (_M8WARM << 40) | (_M8ETMA << 41) | (_M8LTRIG << 42) | (_M8IDF << 43) | (_M8PW << 44),"""
rep(old, old.replace("m8 = _moe8_mod()", "m8 = _moe8_mod(_m8_fixed_ok())"))
rep('_M8PW = int(os.environ.get("MUSE_M8PW", "1"))', '_M8FIX = int(os.environ.get("MUSE_M8FIX", "1"))   # T <= 8: the M8_FIXED moe8 build when the knobs match (v219)\n_M8PW = int(os.environ.get("MUSE_M8PW", "1"))')
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8|_mh)?"', lambda mm: f'"muse_layer_{TAG}{mm.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
