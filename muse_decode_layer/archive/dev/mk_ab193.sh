#!/bin/bash
# ab193: G3_32 retest (verify 32 sliding on attn8g3 instead of attn8g; ab172 D/A v32 1.0028 vs A2 1.0019 = unresolved).
# Python-only knob (same ATTN module). A / A2 = G3_BATCHES (1, 16), B / B2 = (1, 16, 32). verify 32 only, 240 reps.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
NOSC6=1 OGF=1 FP=1 bash dev/mk_final18.sh sub_final20f.py > /dev/null
python3 dev/set_knobs.py sub_v405u.py sub_v408g.py "_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XRBN=2,_XMERGEF=0,_A_HSORT=1,_PSS16=2,_OGRID_FULL=1,_S1R=1,_XFINPP=1" > /dev/null
sed -i 's/^G3_BATCHES = (1, 16)$/G3_BATCHES = (1, 16, 32)/' sub_v408g.py
grep -q "^G3_BATCHES = (1, 16, 32)$" sub_v408g.py
python3 dev/make_ab288.py sub_v408g.py sub_ab193.py ${REPS:-240} 0 '{"G3_BATCHES": (1, 16)}' '[("A2", {"G3_BATCHES": (1, 16)}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab193.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8)]""")
open("sub_ab193.py", "w").write(s)
compile(s, "sub_ab193.py", "exec")
PY
python3 -c "
s = open('sub_ab193.py').read(); n = len(s.encode()); print('sub_ab193.py', n, 'bytes; keell', s.count('keell0renz')); assert n < 1000000"
