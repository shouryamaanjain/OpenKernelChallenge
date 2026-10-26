"""v170 = v169 + moe8 dynamic tail (knob _M8DYN, percent of the quad groups claimed at run time, default 25; needs >= 3
units per cluster, so d1 never uses it): per-SM DRAM bandwidth is unequal under load, so equal static unit ranges left
a tail (H100 trace, 13 small experts: CTA end spread 49 us -> 12 us, 149.7 -> 136.6 us; moe8_test d16-like -11%,
d32-like -14%, d8-hot -7%, d1 / v1 / d32-max unchanged). Every moe8 call passes st["m8am"] (its words 1..2 are the
claim counters, zero at rest). python build_v170.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v169.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v170.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v170"
s = open(SRC).read()
m8 = open(D + "dev/moe8_src.py").read()
m8_src = re.search(r'\nMOE8_SRC = r"""(.*?)"""\n', m8, re.S).group(1)
m8_cpp = re.search(r'\nMOE8_CPP = """(.*?)"""\n', m8, re.S).group(1)
assert "dyn_groups" in m8_src


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:200])
    s = s.replace(old, new)


i = s.index('\nMOE8_SRC = r"""') + len('\nMOE8_SRC = r"""')
j = s.index('"""', i)
old = s[i:j]
defs = "".join(l + "\n" for l in old.split("#include")[0].splitlines() if l.startswith("#define M8_"))
assert m8_src.startswith("\n") and "M8_NCW 16" in defs, defs
s = s[:i] + "\n" + defs + m8_src[1:] + s[j:]
i = s.index('\nMOE8_CPP = """') + len('\nMOE8_CPP = """')
j = s.index('"""', i)
s = s[:i] + m8_cpp + s[j:]
# every moe8 call: dynamic tail bits and the counter words
rep('''st["m8z"], st["mgrid"] | (_M8CAP << 16),
                        p, logits, st["router_bias"], st["g_preexp"], wts, _NOZERO[0])''',
    '''st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32),
                        p, logits, st["router_bias"], st["g_preexp"], wts, st["m8am"])''')
rep('''st["m8z"], st["mgrid"] | (_M8CAP << 16),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, _NOZERO[0])''',
    '''st["m8z"], st["mgrid"] | (_M8CAP << 16) | (_M8DYN << 32),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])''')
rep('''st["mgrid"] | (_M8CAP << 16) | (_MOEH << 24), _NOZERO[0]''', '''st["mgrid"] | (_M8CAP << 16) | (_MOEH << 24) | (_M8DYN << 32), _NOZERO[0]''', 2)
rep('''_MOEH = int(os.environ.get("MUSE_MOEH", "8"))''', '''_M8DYN = int(os.environ.get("MUSE_M8DYN", "25"))   # moe8: percent of the quad groups claimed dynamically (0: off)
_MOEH = int(os.environ.get("MUSE_MOEH", "8"))''')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
