#!/usr/bin/env python3
"""Layer patch: T 17..32 qkv wq (CL 3) ring-config knob MUSE_QWQC="ws,xs" (default empty = (16,16), the base's).
usage: dl_qwq_patch.py BASE OUT --inst "12,24 12,32" [--default "ws,xs"] [--rename SFX]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
inst = [tuple(int(v) for v in t.split(",")) for t in arg("--inst").split()]
dflt, rename = arg("--default"), arg("--rename")
for ws, xs in inst:
    assert ws % 4 == 0, "wq: WS must be a multiple of KQ = 4"
s = open(base).read()


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


i = s.index("#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4)")
j = s.index("\n", i)
s = s[:j] + "".join(f" X(32, 1, 3, {ws}, {xs}, 1, 4)" for ws, xs in inst) + s[j:]
s = rep1(s, """_uk_mod().wq_run(st["uk_qwq_units"], data["attn_input"], qkv_bf, st["uk_qwq_esc"], st["uk_q_KB"], st["uk_q_base"], 32, 1, 3, 16, 16,""",
         """_uk_mod().wq_run(st["uk_qwq_units"], data["attn_input"], qkv_bf, st["uk_qwq_esc"], st["uk_q_KB"], st["uk_q_base"], 32, 1, 3, *(_QWQC or (16, 16)),""")
s = rep1(s, '_UNP_RDMAX = int(os.environ.get("MUSE_UNP_RDMAX", "8"))\n',
         '_UNP_RDMAX = int(os.environ.get("MUSE_UNP_RDMAX", "8"))\n'
         '_QWQC = tuple(int(v) for v in os.environ.get("MUSE_QWQC", "%s").split(",") if v)\n' % dflt)
if dflt:
    assert tuple(int(v) for v in dflt.split(",")) in inst + [(16, 16)]
if rename:
    s = rep1(s, 'load_inline("muse_layer_v388_uk", ', 'load_inline("muse_layer_v388_uk%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (+%d)" % (len(s.encode()) - len(open(base).read().encode())))
