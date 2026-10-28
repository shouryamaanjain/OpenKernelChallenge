"""v240 = v239 with the local / pending-H200 winners as defaults: _QCARVE 58 (T <= 32 qkv launches prefer a 58% shared-
memory carveout so the attention launches during the qkv GEMV) and _OGRID 116 (T <= 8 sliding o-proj on 116 CTAs x 10
stages: all of its tiles before the PDL wait, on SMs without an attention CTA). usage: build_v240.py sub_v239.py out.py"""
import sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
for old, new in (("_QCARVE = -1   # T <= 32", "_QCARVE = 58   # T <= 32"), ("_OGRID = 0   # T <= 8 sliding", "_OGRID = 116   # T <= 8 sliding")):
    assert s.count(old) == 1, old
    s = s.replace(old, new)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
