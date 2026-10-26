"""v158 = v156 + moe8's fused T = 1 mode: no moeprep kernel at T = 1; moe8 waits on the pooler GEMV directly and computes
token 0's top-8 (moeprep's warp code: sigmoid(logit / sqrt 32) + bias keys, ties -> lower expert) and its RMS-normalized
bf16 row (into shared memory) in every CTA; CTA 0 writes ids / weights; the combine kernel re-zeroes the pooler row and
logits (zero-at-rest split-K accumulators, which moeprep cleared before). Saves one PDL boundary on the d1 path.
python build_v158.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v156.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v158.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v158"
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
rep("\n_MOE8_MAXT = 1\n", "\n_MOE8_MAXT = 1\n_MOE8_FUSE = 1   # T = 1: moe8 does moeprep's routing + normalization itself (no moeprep kernel)\n")
old = '''        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
        if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"])
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe)'''
new = '''        if _MOE8 and T == 1 and _MOE8_FUSE:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"],
                        p, logits, st["router_bias"], st["g_preexp"], wts)
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, p, logits)
        else:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
          if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"],
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts)
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0])'''
rep(old, new)
rep('''        else:
          _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],''',
    '''          else:
            _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],''')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
