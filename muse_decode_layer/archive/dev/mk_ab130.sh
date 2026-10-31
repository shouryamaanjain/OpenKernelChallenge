#!/bin/bash
# ab130: the whole Oct 31 package on the H200: A = final3 behaviour (_PX 0, _UKUNP 3, _A7_PDLKV 0, _X_LFTRIG 0,
# _X_XTRIG 0), B / B2 = sub_final5 defaults (PX + wqx + PDLKV + LFTRIG + XTRIG); all six loads. Extra builds compiled in
# prepare: the A7 kv 0 module and the XMOE LFTRIG 0 + XTRIG 0 module.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v336p.py sub_ab130.py ${REPS:-40} 0 '{"_PX": 0, "_UKUNP": 3, "_A7_PDLKV": 0, "_X_LFTRIG": 0, "_X_XTRIG": 0}' '[("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab130.py").read()
old2 = """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()"""
assert s.count(old2) == 1
s = s.replace(old2, old2 + """
        if _xok:   # ab130: the LFTRIG 0 + XTRIG 0 build too (variant A)
            _xs0 = tuple(_xs) + ("-DOKC_LFTRIG=0",) + ("-DOKC_XTRIG=0",)
            def _xrun0():
                try:
                    _X__ext(tuple(_X__main_defines(_xs0)) + _xs0)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun0))
            ths[-1].start()""")
old3 = "for f in (_load, _attn_mod, _A7__att7, _moe_mod,"
assert s.count(old3) == 1
s = s.replace(old3, "for f in (_load, _attn_mod, _A7__att7, (lambda: _A7__att7(kv=0)), _moe_mod,")
open("sub_ab130.py", "w").write(s)
print("sub_ab130.py", len(s.encode()), "bytes")
PY
