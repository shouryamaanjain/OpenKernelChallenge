#!/bin/bash
# ab129: v336 XTRIG (XMOE releases lfin right after its own PDL wait; with v334's LFTRIG the T 17..32 wq unpooler then
# prefetches during the XMOE tail) off (A) vs on (B, B2); d32 / v16 / v32 (lfin shapes).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v336p.py sub_ab129.py ${REPS:-60} 0 '{"_X_XTRIG": 0}' '[("B2", {}), ("A2", {"_X_XTRIG": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab129.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("verify 16", 16, 8), ("verify 32", 32, 8)]""")
old2 = """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()"""
assert s.count(old2) == 1
s = s.replace(old2, old2 + """
        if _xok:   # ab129: the XTRIG=0 build too (variant A), compiled beside the default one
            _xs0 = tuple(_xs) + ("-DOKC_XTRIG=0",)
            def _xrun0():
                try:
                    _X__ext(tuple(_X__main_defines(_xs0)) + _xs0)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun0))
            ths[-1].start()""")
open("sub_ab129.py", "w").write(s)
print("sub_ab129.py", len(s.encode()), "bytes")
PY
