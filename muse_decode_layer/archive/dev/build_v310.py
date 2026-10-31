"""v310 = v301 + a robustness guard: the external MoE (WGS build) needs the PRMT scale decode; when the expert scales
are not PRMT-exact (only outside the generator's [8, 448] range) its fallback build does not compile in our slim copy
(okc::WGS_SLOTS undefined), so prepare() would fail. Now prepare skips the external kernel then and the sibling MoE
serves T > 32. No change for in-range scales (held-out seeds 1 / 2 / 31337 checked).
usage: python dev/build_v310.py   (reads sub_v301.py, writes sub_v310.py)"""
SRC, OUT = "sub_v301.py", "sub_v310.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep("""    if _XMOE:   # v292: the external MAIN build compiles beside ours
        import threading as _thx
        _xs = _x_sfx(weights)

        def _xrun():
            try:
                _X__ext(tuple(_X__main_defines(_xs)) + _xs)
            except BaseException as e:
                errs.append(e)
        ths.append(_thx.Thread(target=_xrun))
        ths[-1].start()""",
    """    _xok = False
    if _XMOE:   # v292: the external MAIN build compiles beside ours
        import threading as _thx
        _xs = _x_sfx(weights)
        _xok = bool(_xs)   # v310: its WGS build needs the PRMT scale decode; otherwise keep the sibling for T > 32

        def _xrun():
            try:
                _X__ext(tuple(_X__main_defines(_xs)) + _xs)
            except BaseException as e:
                errs.append(e)
        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()""")
rep("""    if _XMOE:   # v292: external kernel's weight copies (its build is cached by now)
        st["xmoe"] = _X_prepare(_x_weights(weights))""",
    """    if _XMOE and _xok:   # v292: external kernel's weight copies (its build is cached by now)
        st["xmoe"] = _X_prepare(_x_weights(weights))""")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
