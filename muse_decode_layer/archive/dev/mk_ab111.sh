#!/bin/bash
# ab111: external MoE early weight stream (v311 XEW) off vs on, v16 / v32, search off; both XMOE builds compiled in prepare.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v311r.py sub_ab111.py ${REPS:-30} 0 '{"_XEW": 0}' '[("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab111.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8)]""")
old2 = """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()"""
assert s.count(old2) == 1
s = s.replace(old2, old2 + """
        if _xok:   # ab111: the XEW-off build too (variant A), compiled beside the default one
            def _xrun0():
                try:
                    _X__ext(tuple(_X_MAIN_DEFINES) + _xs)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun0))
            ths[-1].start()""")
open("sub_ab111.py", "w").write(s)
print("sub_ab111.py", len(s.encode()), "bytes")
PY
