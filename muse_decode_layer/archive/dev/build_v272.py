# v272 = v271 + the moe session's v141 flag set as a knob (_MOEX, default 0 for the A/B):
#   bit 0: -DNOCNT on every moe build (no W13 count poll in load_b's W2 path: sentinels decide; their lab95 -1..-1.6%
#          on every A shape), bit 1: -DEARLYARR on the A-only (DBG_NOW) builds (lab95 -0.3..-1%). Their production a32
#          (bs <= 32) = DBG_NOW + EARLYARR + MPASS (+ NOCNT): our recipe 5 at b32 with _MOEX 3.
# _MOEX_PRE: _MOEX values whose moe builds compile in prepare's parallel build phase (A/B probes: no lazy builds).
# usage: python build_v272.py sub_v271.py sub_v272.py
import sys

SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:160])
    s = s.replace(old, new)


rep('''def _moe_flags(b, v):
    """moe build flags of bucket b under recipe v (_MOEV): see build_v227.py"""
    if b == 8:
        return ["-DDBG_NOW"]
    if b == 16:
        return ["-DDBG_NOW", "-DMPASS"] if v in (2, 3, 5) else ["-DWMAX_NV=16"]
    if b == 32:
        return ["-DDBG_NOW", "-DMPASS"] if v == 5 else ["-DWMAX_NV=32"] + (["-DWCE"] if v in (2, 4) else [])
    return ["-DWCE"] if v in (2, 4, 5) else []


def _moe_mod(b=0, v=None):
    v = _MOEV if v is None else v
    key = (bool(v), tuple(_moe_flags(b, v)))''', '''def _moe_flags0(b, v):
    """moe build flags of bucket b under recipe v (_MOEV): see build_v227.py"""
    if b == 8:
        return ["-DDBG_NOW"]
    if b == 16:
        return ["-DDBG_NOW", "-DMPASS"] if v in (2, 3, 5) else ["-DWMAX_NV=16"]
    if b == 32:
        return ["-DDBG_NOW", "-DMPASS"] if v == 5 else ["-DWMAX_NV=32"] + (["-DWCE"] if v in (2, 4) else [])
    return ["-DWCE"] if v in (2, 4, 5) else []


def _moe_flags(b, v, x=None):
    """+ v272: the moe session's v141 flags (_MOEX bit 0 NOCNT everywhere, bit 1 EARLYARR on A-only builds)"""
    x = _MOEX if x is None else x
    f = _moe_flags0(b, v)
    if x & 1:
        f = f + ["-DNOCNT"]
    if (x & 2) and "-DDBG_NOW" in f:
        f = f + ["-DEARLYARR"]
    return f


def _moe_pre():
    """v272: build thunks for the distinct extra moe builds of _MOEX_PRE (x, recipe) pairs (x or (x, v))"""
    seen = {(bool(_MOEV), tuple(_moe_flags(b, _MOEV, _MOEX))) for b in (0, 8, 16, 32)}   # the default builds
    out = []
    for xv in _MOEX_PRE:
        x, v = (xv if isinstance(xv, tuple) else (xv, _MOEV))
        for b in (0, 8, 16, 32):
            key = (bool(v), tuple(_moe_flags(b, v, x)))
            if key not in seen:
                seen.add(key)
                out.append(lambda b_=b, v_=v, x_=x: _moe_mod(b_, v_, x_))
    return tuple(out)


def _moe_mod(b=0, v=None, x=None):
    v = _MOEV if v is None else v
    key = (bool(v), tuple(_moe_flags(b, v, x)))''')
rep('''_MOEV = 2   # moe build recipe:''', '''_MOEX = int(os.environ.get("MUSE_MOEX", "0"))   # v272: moe v141 flags (bit 0 NOCNT, bit 1 EARLYARR on A-only builds)
_MOEX_PRE = []   # v272: other _MOEX values whose moe builds compile in prepare (A/B probes)
_MOEV = 2   # moe build recipe:''')
# prepare: the extra builds in the parallel build phase
old = """(lambda: _moe_mod(32)), _proj_mod) + ((_uk_mod,)"""
assert s.count(old) == 1
s = s.replace(old, """(lambda: _moe_mod(32)), _proj_mod) + _moe_pre() + ((_uk_mod,)""")
s = s.replace('"muse_layer_v271"', '"muse_layer_v272"').replace('"muse_layer_v271_attn"', '"muse_layer_v272_attn"')
s = s.replace('"muse_layer_v271_px"', '"muse_layer_v272_px"').replace('"muse_layer_v271_m8"', '"muse_layer_v272_m8"')
open(DST, "w").write(s)
print("wrote", DST, len(s))
