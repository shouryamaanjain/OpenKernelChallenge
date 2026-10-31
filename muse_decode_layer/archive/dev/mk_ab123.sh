#!/bin/bash
# ab123: v329 = v326 + PDLKV2 (A7 pre-wait K/V, decode sliding B >= 2) + wqx unpooler (32 < T <= 128).
# A = both off (v326 behaviour), B = both on, Bu = wqx only, Bk = PDLKV only; v16 / d16 / d32.
# Local H100: wqx v16 s/f -7 / -9 us (unpooler +22.6 vs +29.5); PDLKV d32 s -1%, d16 s neutral.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/make_ab288.py sub_v329p.py sub_ab123.py ${REPS:-30} 0 '{"_UKUNP": 3, "_A7_PDLKV": 0}' '[("Bu", {"_A7_PDLKV": 0}), ("Bk", {"_UKUNP": 3})]' '()'
python3 - <<'PY'
s = open("sub_ab123.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 16", 16, 8), ("decode 32", 32, 1), ("decode 16", 16, 1)]""")
old2 = "for f in (_load, _attn_mod, _A7__att7, _moe_mod,"
assert s.count(old2) == 1
s = s.replace(old2, "for f in (_load, _attn_mod, _A7__att7, (lambda: _A7__att7(kv=0)), _moe_mod,")
open("sub_ab123.py", "w").write(s)
print("sub_ab123.py", len(s.encode()), "bytes")
PY
