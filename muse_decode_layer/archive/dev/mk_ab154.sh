#!/bin/bash
# ab154: the moe session's MERGEF alone (RBN 2) on the layer's XMOE copy (v373 = v370 + XRBN). B / B2 = MERGEF on (default here),
# A / A2 = both off (= final11's XMOE). Loads: verify 32 / 16, decode 32 (the XMOE shapes).
# The A XMOE build compiles in prepare's parallel phase beside the default one.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v373r.py sub_v373q.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2' > /dev/null
python3 dev/make_ab288.py sub_v373q.py sub_ab154.py ${REPS:-80} 0 '{"_XMERGEF": 0, "_XRBN": 2}' '[("A2", {"_XMERGEF": 0, "_XRBN": 2}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab154.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1)]""")
old2 = """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()"""
assert s.count(old2) == 1
s = s.replace(old2, old2 + """
        if _xok:   # ab154: the A (no MERGEF / RBN) and Bm (MERGEF only) XMOE builds, compiled beside the default one
            for _xd in (("-DOKC_NOFENCE=1",),):
                _xsv = tuple(_xs) + _xd
                def _xrunv(_xsv=_xsv):
                    try:
                        _X__ext(tuple(_X__main_defines(_xsv)) + _xsv)
                    except BaseException as e:
                        errs.append(e)
                ths.append(_thx.Thread(target=_xrunv))
                ths[-1].start()""")
open("sub_ab154.py", "w").write(s)
compile(s, "sub_ab154.py", "exec")
print("sub_ab154.py", len(s.encode()), "bytes; Apache", s.count("Apache"), "keell", s.count("keell0renz"))
PY
