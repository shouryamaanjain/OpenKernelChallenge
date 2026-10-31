#!/bin/bash
# ab128: v334 LFTRIG (lfin releases the T 17..32 unpooler at entry: its pre-wait weight prefetch overlaps lfin) off (A)
# vs on (B, B2); d32 (+ d16 control: no lfin there). Local H100 TL: d32 s -1.6..-2.0 us, d32 f -2.9 us.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v334p.py sub_ab128.py ${REPS:-60} 0 '{"_X_LFTRIG": 0}' '[("B2", {}), ("A2", {"_X_LFTRIG": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab128.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 32", 32, 1), ("decode 16", 16, 1)]""")
old2 = """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()"""
assert s.count(old2) == 1
s = s.replace(old2, old2 + """
        if _xok:   # ab128: the LFTRIG=0 build too (variant A), compiled beside the default one
            _xs0 = tuple(_xs) + ("-DOKC_LFTRIG=0",)
            def _xrun0():
                try:
                    _X__ext(tuple(_X__main_defines(_xs0)) + _xs0)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun0))
            ths[-1].start()""")
open("sub_ab128.py", "w").write(s)
print("sub_ab128.py", len(s.encode()), "bytes")
PY
