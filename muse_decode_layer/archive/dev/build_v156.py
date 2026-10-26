"""v156 = v155 + moe8 (dev/moe8_src.py) for T <= 8: the routed experts as 2-CTA-cluster units (expert, 64-wide quad
of the intermediate dimension) with a distributed-shared-memory swap of the W13 halves, W2 partial sums by red.global into
a zero-at-rest fp32 buffer, and a small combine kernel (post-expert norm, routing weights, re-zero). Knob _MOE8.
python build_v156.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v155.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v156.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v156"
s = open(SRC).read()
m8 = open(D + "dev/moe8_src.py").read()
m8_src = re.search(r'\nMOE8_SRC = r"""(.*?)"""\n', m8, re.S).group(1)
m8_cpp = re.search(r'\nMOE8_CPP = """(.*?)"""\n', m8, re.S).group(1)
m8_quads = m8[m8.index("def w2_quads(mw2):"):]
m8_quads = m8_quads.replace('__import__("torch").cat', "torch.cat").replace("def w2_quads(", "def _m8_w2_quads(")


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("\nSIB_MAX_M = 256\n", '''
# --- moe8: routed experts for T <= 8 (2-CTA clusters, DSMEM swap of the W13 halves, W2 partials by red.global) ---
MOE8_SRC = r"""''' + m8_src + '''"""
MOE8_CPP = """''' + m8_cpp + '''"""
_m8 = None


def _moe8_mod():
    global _m8
    if _m8 is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _m8 = load_inline("muse_layer_''' + TAG + '''_m8", cpp_sources=MOE8_CPP, cuda_sources=MOE8_SRC, functions=["moe8_run", "moe8c_run"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    return _m8


''' + m8_quads.rstrip() + '''


_MOE8 = 1   # T <= _MOE8_MAXT: moe8 instead of the moe session's kernel
_MOE8_MAXT = 1

SIB_MAX_M = 256
''')
rep("(_load, _attn_mod, _moe_mod, _proj_mod) + ((_uk_mod,) if _UKUNP else ())",
    "(_load, _attn_mod, _moe_mod, _proj_mod) + ((_uk_mod,) if _UKUNP else ()) + ((_moe8_mod,) if _MOE8 else ())")
rep('''    st["mprevr"] = torch.full((2 * 8192,), 32, dtype=torch.uint8, device=dev)   # moe v107: last call's routing per copy\n''',
    '''    st["mprevr"] = torch.full((2 * 8192,), 32, dtype=torch.uint8, device=dev)   # moe v107: last call's routing per copy
    if _MOE8:   # moe8: W2 re-cut per 64-wide quad of the intermediate dimension; fp32 W2 partial sums, zero at rest
        st["mw2q"] = _m8_w2_quads(st["mw2"])
        st["m8z"] = torch.zeros((8 * 8, 4096), dtype=torch.float32, device=dev)
        st["m8cnt"] = torch.zeros((4,), dtype=torch.int32, device=dev)
''')
old = '''        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],'''
new = '''        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
        if _MOE8 and T <= _MOE8_MAXT:
            m8 = _moe8_mod()
            m8.moe8_run(pn, ids, data["local_start"], st["mw1"], st["mw2q"], st["mgs1"], st["mgs2"], st["m8z"], st["mgrid"])
            m8.moe8c_run(st["m8z"], ids, data["local_start"], wts, st["post_w32"], moe)
        else:
          _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],'''
rep(old, new)
s = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
