"""v350 = v349 + _XMFIN_MINT: MFIN only for T >= _XMFIN_MINT (33): local H100 v348 vs v347 (2 rounds): v32 -1.0%,
v16 -0.3%, d32 +0.7% (the in-kernel final costs more than lfin at 32 tokens). Both XMOE builds compile in prepare.
usage: python dev/build_v350.py sub_v349.py sub_v350.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, """def _x_kdefs(xs):   # v345: the knob-dependent XMOE defines (and which WGS copy they need)""",
        """def _x_kdefs(xs, T=None):   # v345: the knob-dependent XMOE defines (and which WGS copy they need); v350: T (MFIN floor)""")
s = rep(s, """    d += (("-DOKC_MFIN=1",) if _XMFIN else ())""",
        """    d += (("-DOKC_MFIN=1",) if (_XMFIN and (T is None or T >= _XMFIN_MINT)) else ())""")
s = rep(s, """    d += (("-DOKC_WGSWPR=1",) if _XWPR else ()) + (("-DOKC_YBF=1",) if (_XYBF and (_XLFIN or _XMFIN)) else ())""",
        """    d += (("-DOKC_WGSWPR=1",) if _XWPR else ()) + (("-DOKC_YBF=1",) if (_XYBF and (_XLFIN or _XMFIN)) else ())   # (YBF: lfin or MFIN reads bf16)""")
s = rep(s, """    kd, xw = _x_kdefs(xs)   # v345
    xsf = xsf + kd""", """    kd, xw = _x_kdefs(xs, T)   # v345 (v350: T decides MFIN)
    xsf = xsf + kd""")
s = rep(s, """    lf = _XLFIN and not _XMFIN   # v348: MFIN finishes inside the MoE kernel""",
        """    lf = _XLFIN and "-DOKC_MFIN=1" not in kd   # v348: MFIN finishes inside the MoE kernel""")
s = rep(s, """_XMFIN = int(os.environ.get("MUSE_XMFIN", "1"))""", """_XMFIN = int(os.environ.get("MUSE_XMFIN", "1"))
_XMFIN_MINT = int(os.environ.get("MUSE_XMFIN_MINT", "33"))   # v350: MFIN for T >= this (lfin below)""")
# prepare: also compile the below-floor (lfin) variant when the XMOE serves tokens below the MFIN floor
s = rep(s, """        _xkd = _x_kdefs({"sc6": _x6, "w6": 1, "w": None})[0]                               #  as in _X_prepare)""",
        """        _xkd = _x_kdefs({"sc6": _x6, "w6": 1, "w": None})[0]                               #  as in _X_prepare)
        _xkd0 = _x_kdefs({"sc6": _x6, "w6": 1, "w": None}, _XMOE_MINT)[0]   # v350: the T < _XMFIN_MINT variant""")
s = rep(s, """            for _ov in _X_PRE:   # v347: probe variants' XMOE builds""",
        """            if _xkd0 != _xkd:   # v350
                def _xrun0(_kdv=_xkd0):
                    try:
                        _X__ext(tuple(_X__main_defines(_xs + _kdv)) + _xs + _kdv)
                    except BaseException as e:
                        errs.append(e)
                ths.append(_thx.Thread(target=_xrun0))
                ths[-1].start()
            for _ov in _X_PRE:   # v347: probe variants' XMOE builds""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
