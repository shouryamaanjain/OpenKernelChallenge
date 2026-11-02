"""Probe-only patch (H200 in-job A/B of SC6): keep the unpacked expert tiles beside the packed ones, pick them per
_SC6ON in kernel_fn, key the moe8 / sibling builds by an explicit sc6 flag and compile the non-SC6 twins in prepare's
parallel build phase (no global flips inside build threads).
usage: python dev/build_ab190.py in.py out.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, "def _moe_flags(b, v, x=None):", "def _moe_flags(b, v, x=None, sc6=None):")
s = rep(s, "    if _SC6ON and b in (8, 16):", "    if (_SC6ON if sc6 is None else sc6) and b in (8, 16):")
s = rep(s, "def _moe_mod(b=0, v=None, x=None):", "def _moe_mod(b=0, v=None, x=None, sc6=None):")
s = rep(s, "    v = _MOEV if v is None else v\n    key = (bool(v), tuple(_moe_flags(b, v, x)))\n", "    v = _MOEV if v is None else v\n    key = (bool(v), tuple(_moe_flags(b, v, x, sc6)))\n")
s = rep(s, "def _moe8_mod(fixed=False):", "def _moe8_mod(fixed=False, sc6=None):\n    sc6 = _SC6ON if sc6 is None else sc6\n    fk = (fixed, sc6)")
s = rep(s, "    if fixed not in _m8_builds:", "    if fk not in _m8_builds:")
s = rep(s, '_m8_builds[fixed] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else "") + ("_sc6" if _SC6ON else "")',
        '_m8_builds[fk] = load_inline("muse_layer_v384_m8" + (("f" if fixed == 1 else "f2") if fixed else "") + ("_sc6" if sc6 else "")')
s = rep(s, '(["-DSC6"] if _SC6ON else []), verbose=False)', '(["-DSC6"] if sc6 else []), verbose=False)')
s = rep(s, "    _m8 = _m8_builds[False] if False in _m8_builds else _m8_builds[fixed]\n    return _m8_builds[fixed]",
        "    _m8 = _m8_builds[fk]\n    return _m8_builds[fk]")
# non-SC6 twins in the parallel build phase (only when SC6 is on: the probe's A variant)
s = rep(s, "    ths = [threading.Thread(target=run, args=(f,)) for f in (",
        "    tw = ((lambda: _moe_mod(8, sc6=False)), (lambda: _moe_mod(16, sc6=False)), (lambda: _moe8_mod(_M8FIXV, sc6=False))) if _SC6ON else ()\n"
        "    ths = [threading.Thread(target=run, args=(f,)) for f in tw + (")
# unpacked copies + per-variant selection
s = rep(s, '''    if _SC6ON:
        st["mw1"] = torch.stack([_sc6_gran(x) for x in st["mw1"]])''', '''    if _SC6ON:
        st["mw1u"], st["mw2u"], st["mw2qu"] = st["mw1"], st["mw2"], st["mw2q"]
        st["mw1"] = torch.stack([_sc6_gran(x) for x in st["mw1"]])''')
k0 = s.index("\ndef kernel_fn(")
k1 = s.index("\ndef ", k0 + 5)
body = s[k0:k1]
n = body.count('st["mw1"]') + body.count('st["mw2"]') + body.count('st["mw2q"]')
assert n >= 4, n
body = body.replace('st["mw1"]', 'st["mw1" if _SC6ON else "mw1u"]').replace('st["mw2"]', 'st["mw2" if _SC6ON else "mw2u"]').replace('st["mw2q"]', 'st["mw2q" if _SC6ON else "mw2qu"]')
s = s[:k0] + body + s[k1:]
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes;", n, "tensor uses switched")
