"""v410 MERGEF at T >= _XMERGEF_MINT only (ab195 H200 in-layer: MERGEF v32 +0.5%, v16 0, d32 -0.3%): the XMOE MAIN build
with -DOKC_MERGEF=1 serves T >= 129 (v32), the plain one T 17..128; prepare compiles both in its parallel phase.
usage: python3 dev/build_v410.py src.py out.py"""
import sys

src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("""    xsf = xsf + (("-DOKC_MERGEF=1",) if (_XMERGEF and xs["sfx"]) else ())
""", """    xsf = xsf + (("-DOKC_MERGEF=1",) if (_XMERGEF and T >= _XMERGEF_MINT and xs["sfx"]) else ())   # v410
""")
rep("""        if _xok and _XFINPP_PRE:   # v408: the opposite FINPP variant too (in-job A/B probes)
""", """        if _xok and _XMERGEF and _XMERGEF_MINT > 17:   # v410: the plain (no MERGEF) build serves T < _XMERGEF_MINT
            def _xrun4():
                try:
                    _xd = tuple(f for f in _xs + _x_extra_defs(_xs) if f != "-DOKC_MERGEF=1")
                    _X__ext(tuple(_X__main_defines(_xd)) + _xd)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun4))
            ths[-1].start()
        if _xok and _XFINPP_PRE:   # v408: the opposite FINPP variant too (in-job A/B probes)
""")
rep("""_XMERGEF = int(os.environ.get("MUSE_XMERGEF", """, """_XMERGEF_MINT = int(os.environ.get("MUSE_XMERGEF_MINT", "129"))   # v410: MERGEF only from this T
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", """)
open(out_f, "w").write(s)
compile(s, out_f, "exec")
print("wrote", out_f, len(s.encode()))
