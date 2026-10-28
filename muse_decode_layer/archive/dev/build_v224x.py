"""v224x (experiment) = v219 with the T >= 16 MoE rebased to the moe session's v134c (CMPCT + the bs <= 8 build with
every W path compiled out, -DDBG_NOW) and a T <= 8 bucket for it: _moe_bk(T) = 8 -> -DDBG_NOW. With _MOE8 = 0 the
layer's T <= 8 calls run that build instead of moe8 (self A/B knob). usage: python build_v224x.py sub_v219c.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:70], s.count(old))
    s = s.replace(old, new)


rep("    return (16 if T <= 16 else 32 if T <= 32 else 0) if _MOEBK else 0\n",
    "    return (8 if T <= 8 else 16 if T <= 16 else 32 if T <= 32 else 0) if _MOEBK else 0\n")
rep("['-DMOE_CW', '-DEARLY2', '-DDEPTHF=2', '-DLTOUCH', '-DHTOUCH', '-DDQ_GRAB=1', '-DWMMA16'] + ([f\"-DWMAX_NV={b}\"] if b else [])",
    "['-DCMPCT', '-DMOE_CW', '-DEARLY2', '-DDEPTHF=2', '-DLTOUCH', '-DHTOUCH', '-DDQ_GRAB=1', '-DWMMA16'] + ([\"-DDBG_NOW\"] if b == 8 else [f\"-DWMAX_NV={b}\"] if b else [])")
rep("(_load, _attn_mod, _moe_mod, (lambda: _moe_mod(16)), (lambda: _moe_mod(32)), _proj_mod)",
    "(_load, _attn_mod, _moe_mod, (lambda: _moe_mod(8)), (lambda: _moe_mod(16)), (lambda: _moe_mod(32)), _proj_mod)")
s = re.sub(r'"muse_layer_v219c', '"muse_layer_v224x', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
