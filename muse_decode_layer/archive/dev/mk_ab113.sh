#!/bin/bash
# ab113: XMOE consumer-side W-CSC (v313, the moe session's tools/patch_xcsc.py) off vs on, v16 / v32, search off;
# both XMOE builds (plain + CSC) compiled in prepare. Grid-92 emulation predicted neutral (v16 -0.8/-3.9, v32 +1.4/+1.1 us).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v313r.py sub_ab113.py ${REPS:-30} 0 '{"_X_XCSC": False}' '[("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab113.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8)]""")
old2 = """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()"""
assert s.count(old2) == 1
s = s.replace(old2, old2 + """
        if _xok:   # ab113: the plain (non-CSC) build too (variant A), compiled beside the CSC one
            _xs0 = tuple(d for d in _xs if d != "-DOKC_CSC=1")
            def _xrun0():
                try:
                    _X__ext(tuple(_X__main_defines(_xs0)) + _xs0)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun0))
            ths[-1].start()""")
open("sub_ab113.py", "w").write(s)
print("sub_ab113.py", len(s.encode()), "bytes")
PY
