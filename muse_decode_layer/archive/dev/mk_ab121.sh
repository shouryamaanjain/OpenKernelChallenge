#!/bin/bash
# ab121: v327 LFWARM (XMOE early trigger + lfin dry pass) off vs on, d32 / v16 / v32 (the XMOE shapes);
# both XMOE builds (default + -DOKC_LFWARM=0) compiled in prepare. Local H100 TL: lfin -0.5..-1.1 us, spans -0.4..-1.4 us.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v327p.py sub_ab121.py ${REPS:-30} 0 '{"_X_LFWARM": 0}' '[("B2", {}), ("A2", {"_X_LFWARM": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab121.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1)]""")
old2 = """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()"""
assert s.count(old2) == 1
s = s.replace(old2, old2 + """
        if _xok:   # ab121: the LFWARM=0 build too (variant A), compiled beside the default one
            _xs0 = tuple(_xs) + ("-DOKC_LFWARM=0",)
            def _xrun0():
                try:
                    _X__ext(tuple(_X__main_defines(_xs0)) + _xs0)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun0))
            ths[-1].start()""")
open("sub_ab121.py", "w").write(s)
print("sub_ab121.py", len(s.encode()), "bytes")
PY
