#!/bin/bash
# ab122: v328 PDLKV2 (A7 pre-wait K/V gathers on decode sliding B >= 2) off vs on (B), on only for B >= 17 (Bm), d16 / d32;
# both A7 builds (kv 0 / 1) compiled in prepare. Local H100 TL: d32 s -1.2/-1.9 us, d16 s +0.1/+1.6 us.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v328p.py sub_ab122.py ${REPS:-30} 0 '{"_A7_PDLKV": 0}' '[("Bm", {"_A7_PDLKV_MINB": 17}), ("B2", {}), ("A2", {"_A7_PDLKV": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab122.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 16", 16, 1), ("decode 32", 32, 1)]""")
old2 = "for f in (_load, _attn_mod, _A7__att7, _moe_mod,"
assert s.count(old2) == 1
s = s.replace(old2, "for f in (_load, _attn_mod, _A7__att7, (lambda: _A7__att7(kv=0)), _moe_mod,")
open("sub_ab122.py", "w").write(s)
print("sub_ab122.py", len(s.encode()), "bytes")
PY
