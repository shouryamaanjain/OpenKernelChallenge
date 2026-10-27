"""v202 = base + the moe session's v126 W-unit cost model (WC16/32/48/64 = 152/182/208/244 instead of v118's
156/172/195/218: heavier-N W units get more CTAs; their lab62 wcD -0.70% geo, v16 -2.0..-2.4%; v126 scored 2.2394 vs
v118 2.2075 on their board). The rest of v119-v126 is opt-in flags (off by default). python build_v202.py base out tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("""#define WC16 156
#define WC32 172
#define WC48 195
#define WC64 218""", """#define WC16 152
#define WC32 182
#define WC48 208
#define WC64 244""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
