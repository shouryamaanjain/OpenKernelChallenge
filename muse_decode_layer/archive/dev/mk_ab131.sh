#!/bin/bash
# ab131: A7 PDLKV in SPEC mode (_A7_PDLKV 3: also B = 1 full decode) vs 1 (default); d1 only. On the H200 A7's d1 f
# CTAs enter during the qkv GEMV (TL: attention start 2.1 us; on the H100 only at 10 us, so the H100 cannot see it).
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v336p.py sub_ab131.py ${REPS:-60} 0 '{}' '[("Bs", {"_A7_PDLKV": 3}), ("Bs2", {"_A7_PDLKV": 3})]' '()'
python3 - <<'PY'
s = open("sub_ab131.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("decode 1", 1, 1)]""")
old3 = "for f in (_load, _attn_mod, _A7__att7, _moe_mod,"
assert s.count(old3) == 1
s = s.replace(old3, "for f in (_load, _attn_mod, _A7__att7, (lambda: _A7__att7(kv=3)), _moe_mod,")
open("sub_ab131.py", "w").write(s)
print("sub_ab131.py", len(s.encode()), "bytes")
PY
