#!/bin/bash
# ab195: H200 in-job A/B of XMOE MERGEF (the moe session's H200 win: xlab63 ~-0.14% on top of NOFENCE) on the final20f
# code (QLA + FINPP). A / A2 = MERGEF off (final20f), B / B2 = MERGEF on; the opposite XMOE variant is compiled in
# prepare's parallel phase. Loads: verify 32, verify 16, decode 32 (XMOE), decode 16 = control.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
NOSC6=1 OGF=1 FP=1 bash dev/mk_final18.sh sub_final20f.py > /dev/null
cmp sub_final20f.py <(git show HEAD:sub_final20f.py 2>/dev/null) >/dev/null 2>&1 || true
python3 dev/set_knobs.py sub_v405u.py sub_v408m.py "_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=1,_A_HSORT=1,_PSS16=2,_OGRID_FULL=1,_S1R=1,_XFINPP=1" > /dev/null
python3 - <<'PY'
s = open("sub_v408m.py").read()
old = """        if _xok and _XFINPP_PRE:   # v408: the opposite FINPP variant too (in-job A/B probes)
"""
new = """        if _xok:   # ab195: the opposite MERGEF variant too
            def _xrun3():
                try:
                    _xd = _xs + _x_extra_defs(_xs)
                    _xd = tuple(f for f in _xd if f != "-DOKC_MERGEF=1") if "-DOKC_MERGEF=1" in _xd else (
                        tuple(f for f in _xd if f == "-DOKC_NOFENCE=1") + ("-DOKC_MERGEF=1",) + tuple(f for f in _xd if f != "-DOKC_NOFENCE=1"))
                    _X__ext(tuple(_X__main_defines(_xd)) + _xd)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun3))
            ths[-1].start()
        if _xok and _XFINPP_PRE:   # v408: the opposite FINPP variant too (in-job A/B probes)
"""
assert s.count(old) == 1
s = s.replace(old, new)
open("sub_v408m.py", "w").write(s)
PY
python3 dev/make_ab288.py sub_v408m.py sub_ab195.py ${REPS:-120} 0 '{"_XMERGEF": 0}' '[("A2", {"_XMERGEF": 0}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab195.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8), ("decode 32", 32, 1), ("decode 16", 16, 1)]""")
open("sub_ab195.py", "w").write(s)
compile(s, "sub_ab195.py", "exec")
PY
python3 -c "
s = open('sub_ab195.py').read(); n = len(s.encode()); print('sub_ab195.py', n, 'bytes; keell', s.count('keell0renz')); assert n < 1000000"
