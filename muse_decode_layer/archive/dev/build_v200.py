"""v200 = base + robustness at batch sizes the scored set never reaches (the final review reruns nearby shapes):
T > 256 (e.g. batch 33 x q_len 8 = 264) asserted in kernel_fn (persistent MoE row buffers hold 256 tokens): fresh pn /
moe rows above that (the moe kernel's host loop already runs > 256 tokens as consecutive launches); bnd5 only up to
T = 528 (its TORCH_CHECK), boundary1 / boundary2 above. python build_v200.py base out tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("""    if _PBUF:   # persistent MoE input / output rows (fixed, 2 MB-aligned addresses)
        moe = st["moe_buf"][:T]
        pn = st["pn_buf"][:T]""", """    if _PBUF and T <= SIB_MAX_M:   # persistent MoE input / output rows (fixed, 2 MB-aligned addresses)
        moe = st["moe_buf"][:T]
        pn = st["pn_buf"][:T]""")
rep("""    assert T <= SIB_MAX_M
""", "")
rep("""    elif _BND5:""", """    elif _BND5 and T <= 528:""", 2)
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
