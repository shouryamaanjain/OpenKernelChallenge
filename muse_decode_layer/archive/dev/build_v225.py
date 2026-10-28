"""v225 = the v223 chain on the T >= 16 MoE rebased to the moe session's v134c (dev/rebase_moe2.py v134 -> v134c on
v219, then build_v220..v223) + a T <= 8 bucket of that kernel: _moe_bk(T) = 8 -> -DDBG_NOW (every W path compiled out,
4.5K instructions). Knob _MOE8: 1 = moe8 at T <= 8 (v223), 0 = the moe session's DBG_NOW build at T <= 8.
usage: python build_v225.py c223.py OUT.py MOE8_DEFAULT [MOE8_MAXT] [TAG]"""
import re, sys

SRC, OUT, M8 = sys.argv[1], sys.argv[2], int(sys.argv[3])
M8T = int(sys.argv[4]) if len(sys.argv) > 4 else 8
TAG = sys.argv[5] if len(sys.argv) > 5 else 'v225'
s = open(SRC).read()


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:80], s.count(old))
    s = s.replace(old, new)


rep("    return (16 if T <= 16 else 32 if T <= 32 else 0) if _MOEBK else 0\n",
    "    return (8 if T <= 8 else 16 if T <= 16 else 32 if T <= 32 else 0) if _MOEBK else 0\n")
rep("['-DDQ_GRAB=1', '-DWMMA16'] + ([f\"-DWMAX_NV={b}\"] if b else [])".replace("['-DDQ_GRAB=1', ", "'-DDQ_GRAB=1', "),
    "'-DDQ_GRAB=1', '-DWMMA16'] + ([\"-DDBG_NOW\"] if b == 8 else [f\"-DWMAX_NV={b}\"] if b else [])")
rep("(_load, _attn_mod, _moe_mod, (lambda: _moe_mod(16)), (lambda: _moe_mod(32)), _proj_mod)",
    "(_load, _attn_mod, _moe_mod, (lambda: _moe_mod(8)), (lambda: _moe_mod(16)), (lambda: _moe_mod(32)), _proj_mod)")
rep("_MOE8 = 1   # T <= _MOE8_MAXT: moe8 instead of the moe session's kernel",
    f"_MOE8 = {M8}   # T <= _MOE8_MAXT: moe8 (1) or the moe session's kernel (0: its v134c DBG_NOW build, no W paths)")
rep("1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else 0) << 1)", "1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1)")
m_ = re.search(r"^_MPETRIG = .*$", s, re.M)
s = s[:m_.end()] + "\n_MPETRIGS = 0   # T <= 8 on the moe session's kernel (_MOE8 0): moeprep releases its dependents at entry too (1)" + s[m_.end():]
rep("_MOE8_MAXT = 8 ", f"_MOE8_MAXT = {M8T} ")
# moe8 (T <= _MOE8_MAXT) keeps moeprep's routing whatever _RIKMAX (in-kernel routing applies to the moe session's kernel)
rep("    if T <= GEMV_MAX_T and T > _RIKMAX:\n", "    if T <= GEMV_MAX_T and (T > _RIKMAX or (_MOE8 and T <= _MOE8_MAXT)):\n")
s = re.sub(r'"muse_layer_v223', '"muse_layer_' + TAG, s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
