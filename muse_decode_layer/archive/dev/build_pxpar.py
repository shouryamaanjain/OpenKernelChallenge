"""Prepare-time build list: PX compiled in the parallel build phase (was compiled serially after the join), and the
builds the shipped configuration never calls are left to lazy compilation (sibling b=0 / b=32 when XMOE serves T >= 17,
the non-fixed moe8 when the fixed build is used). Same modules, same kernels; shorter cold prepare.
usage: python dev/build_pxpar.py in.py out.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()
old = """    ths = [threading.Thread(target=run, args=(f,)) for f in (_load, _attn_mod, _A7__att7, _lv_mod, _moe_mod, (lambda: _moe_mod(8)), (lambda: _moe_mod(16)), (lambda: _moe_mod(32)), _proj_mod) + _moe_pre() + ((_uk_mod,) if (_UKUNP or _QRD) else ()) + ((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ())]"""
new = """    xm = bool(_XMOE and _XMOE_MINT <= 17 and _MOEBK)
    m8 = ((lambda: _moe8_mod(_M8FIXV)),) if _m8_fixed_ok() else (_moe8_mod,)
    ths = [threading.Thread(target=run, args=(f,)) for f in ((_px_mod,) if _PX else ()) + (_load, _attn_mod, _A7__att7, _lv_mod, (lambda: _moe_mod(8)), (lambda: _moe_mod(16)), _proj_mod) + (() if xm else (_moe_mod, (lambda: _moe_mod(32)))) + _moe_pre() + ((_uk_mod,) if (_UKUNP or _QRD) else ()) + (m8 if _MOE8 else ())]"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, new)
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
