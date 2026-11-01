#!/bin/bash
# ab148: LFK (our lfin final-combine kernel loops over ceil(M / nsm) tokens per CTA: one wave at T 256) off (A, A2) vs on
# (B, B2). Base v361 = v356 + LFK. Only T > 132 changes (verify 32). Loads: verify 32.
set -e
cd /home/ubuntu/okc-work/muse_decode_layer
python3 dev/set_knobs.py sub_v361r.py sub_v361p.py '_XMOE_MINT=17,_BND6=0,_WCMS=0,_A7_MINB=2,_A7_PDLKV_MINB=17' > /dev/null
python3 dev/make_ab288.py sub_v361p.py sub_ab148.py ${REPS:-80} 0 '{"_LFK": 0}' '[("B2", {}), ("A2", {"_LFK": 0})]' '()'
python3 - <<'PY'
s = open("sub_ab148.py").read()
old = """    shapes = [("verify 16", 16, 8), ("verify 32", 32, 8), ("decode 32", 32, 1),
              ("decode 16", 16, 1), ("verify 1", 1, 8), ("decode 1", 1, 1)]"""
assert s.count(old) == 1
s = s.replace(old, """    shapes = [("verify 32", 32, 8)]""")
open("sub_ab148.py", "w").write(s)
compile(s, "sub_ab148.py", "exec")
n = len(s.encode())
print("sub_ab148.py", n, "bytes; Apache", s.count("Apache"), "keell", s.count("keell0renz"))
assert n < 1_000_000
PY
