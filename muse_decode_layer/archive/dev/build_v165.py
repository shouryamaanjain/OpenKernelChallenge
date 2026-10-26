"""v165 = v164 + moe8 fused v2 at T = 1 (_MOE8_FUSE2): no moeprep kernel; moe8 routes token 0 itself (warp 0: the
sigmoid + bias top-8, moeprep's warp code) and feeds the W13 MMAs bf16(p * gain) straight from the pooler output; the
row's RMS factor r = rsqrt(mean p^2 + 1e-5) is applied to the W13 sums before the SwiGLU (W13 (r x) = r W13 x), so no
CTA waits for a normalization pass (v158's fused mode normalized first: +1.5 us); p and the logits (zero-at-rest split-K
accumulators) are cleared by the unpooler's side warp instead of the combine (+0.7 us in v158). Also the current
dev/moe8_src.py (first token-row loads before the first weight TMA).  python build_v165.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v164.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v165.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v165"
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
old_head = s[i:s.index("#include", i)]   # v162's injected build defines (before the first #include)
defines = "".join(l + "\n" for l in old_head.split("\n") if l.startswith("#define M8_"))
s = s[:i] + "\n" + defines + m8_src.lstrip("\n") + s[j:]
i = s.index('\nMOE8_CPP = """') + len('\nMOE8_CPP = """')
j = s.index('"""', i)
s = s[:i] + m8_cpp + s[j:]
rep('''        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
        if _MOE8 and T <= _MOE8_MAXT:''', '''        if _MOE8 and T == 1 and _MOE8_FUSE2 and T <= _MOE8_MAXT:
            # fused v2: moe8 routes token 0 and reads the pooler output itself; the unpooler's side warp clears p / logits
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16),
                        p, logits, st["router_bias"], st["g_preexp"], wts)
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"])
            plz = st["ws_acc"][T * HIDDEN:T * (HIDDEN + D_EXPERT + N_EXPERTS)]
        elif True:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
          if _MOE8 and T <= _MOE8_MAXT:''')
rep('''            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts)
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"])
        else:
          _moe_mod().moe_forward(''', '''            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"] | (_M8CAP << 16),
                        _NOZERO[0], _NOZERO[0], _NOZERO[0], _NOZERO[0], wts)
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe, _NOZERO[0], _NOZERO[0], st["mgs2"])
          else:
            _moe_mod().moe_forward(''')
rep('''        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)''',
    '''        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)''')
rep("\n_OPCAP = ", "\n_MOE8_FUSE2 = int(os.environ.get(\"MUSE_MOE8_FUSE2\", \"0\"))   # T = 1: moe8 routes + reads the pooler output itself (no moeprep)\n_OPCAP = ")
# plz default
rep('''    if T <= GEMV_MAX_T and T > _RIKMAX:''', '''    plz = None   # fused v2: p / logits, cleared by the unpooler's side warp
    if T <= GEMV_MAX_T and T > _RIKMAX:''')
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
