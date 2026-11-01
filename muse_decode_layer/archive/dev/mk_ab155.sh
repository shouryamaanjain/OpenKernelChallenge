#!/bin/bash
# ab155: attn8g3 for verify 32 sliding (G3_BATCHES (1, 16, 32), the attention session's v395 setting: their H200 verify32
# sliding attention 12.16 -> 11.54 / 12.26 -> 11.46 us) on the v374h base. B / B2 = (1, 16, 32), A / A2 = (1, 16) (final11).
# Loads: verify 32 (+ verify 16 as a control: unchanged in every variant).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v375r.py sub_v375q.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17,_XMERGEF=0,_XRBN=2,_PX=0' > /dev/null
sed -i 's/^G3_BATCHES = (1, 16)$/G3_BATCHES = (1, 16, 32)/' sub_v375q.py
grep -q "^G3_BATCHES = (1, 16, 32)$" sub_v375q.py
python3 dev/make_ab288.py sub_v375q.py sub_ab155.py ${REPS:-120} 0 '{"G3_BATCHES": (1, 16)}' '[("A2", {"G3_BATCHES": (1, 16)}), ("B2", {})]' '()'
python3 - <<'PY'
s = open("sub_ab155.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8), ("verify 16", 16, 8)]""")
open("sub_ab155.py", "w").write(s)
compile(s, "sub_ab155.py", "exec")
print("sub_ab155.py", len(s.encode()), "bytes; Apache", s.count("Apache"), "keell", s.count("keell0renz"))

PY
python3 dev/drop_src.py sub_ab155.py PX_SRC
