#!/bin/bash
# ab124: v330 XEW (XMOE weight producer starts right after wgs_ranges, before the gather) off (A) vs on (B, B2);
# v32 / v16 / d32. H100 + grid-92 emulation said neutral (v311); never run on the H200.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v330p.py sub_ab124.py ${REPS:-30} 0 '{}' '[("Bx", {"_XEW": 1}), ("Bx2", {"_XEW": 1})]' '()'
python3 - <<'PY'
s = open("sub_ab124.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1)]""")
old2 = """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()"""
assert s.count(old2) == 1
s = s.replace(old2, old2 + """
        if _xok:   # ab124: the XEW build too (variant B), compiled beside the default one
            def _xrun1():
                try:
                    _X__ext(tuple(_X_MAIN_DEFINES) + ("-DOKC_XEW=1",) + tuple(_xs))
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun1))
            ths[-1].start()""")
open("sub_ab124.py", "w").write(s)
print("sub_ab124.py", len(s.encode()), "bytes")
PY
