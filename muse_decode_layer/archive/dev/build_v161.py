"""v161 = v156 + moe8 v5 (T <= 32 with 8-token chunks; see dev/moe8_src.py) on the v160 base: moe8 v4 (dev/moe8_src.py): routing tables by match_any (no serial scan), pre-wait loads of ls / global
scales, W2 epilogue staged through shared memory into red.global.add.v4 (no divergent branches; the W2 global scale moved
into the combine), barrier-free W2 entry (the partner's "buffer free" signal one iteration later, relaxed), the m-tile
reduce split over warp pairs, fast-divide SiLU. Compute-only (no weight traffic) H100: d1 E=2 21.6 -> 19.0 us,
v1 E=7 60.5 -> 50.5 us.  python build_v160.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v156.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v161.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v161"
s = open(SRC).read()
m8 = open(D + "dev/moe8_src.py").read()
m8_src = re.search(r'\nMOE8_SRC = r"""(.*?)"""\n', m8, re.S).group(1)
m8_cpp = re.search(r'\nMOE8_CPP = """(.*?)"""\n', m8, re.S).group(1)


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


i = s.index('\nMOE8_SRC = r"""') + len('\nMOE8_SRC = r"""')
j = s.index('"""', i)
s = s[:i] + m8_src + s[j:]
i = s.index('\nMOE8_CPP = """') + len('\nMOE8_CPP = """')
j = s.index('"""', i)
s = s[:i] + m8_cpp + s[j:]
rep('''            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"])
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe)''',
    '''            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts)
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"])''')
rep('''        st["m8z"] = torch.zeros((8 * 8, 4096), dtype=torch.float32, device=dev)''',
    '''        st["m8z"] = torch.zeros((32 * 8, 4096), dtype=torch.float32, device=dev)''')
rep('''_MOE8_MAXT = 1
''', '''_MOE8_MAXT = int(os.environ.get("MUSE_MOE8_MAXT", "1"))   # moe8 handles T <= 32 (8-token chunks per expert)
_M8CAP = int(os.environ.get("MUSE_M8CAP", "0"))   # moe8: at most this many weight stages issued but not landed (0: off)
''')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
