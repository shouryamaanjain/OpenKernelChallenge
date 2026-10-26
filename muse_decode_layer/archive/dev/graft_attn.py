"""Graft the attention (ATTN_SRC, the split-choice block and kernel_fn's attention dispatch) of FROM into INTO.
python graft_attn.py FROM.py INTO.py OUT.py TAG"""
import re, sys

FROM, INTO, OUT, TAG = sys.argv[1:5]
a, b = open(FROM).read(), open(INTO).read()


def span(s, start, end, after=0):
    i = s.index(start, after)
    j = s.index(end, i + len(start))
    return i, j


def graft(a, b, start, end):
    ia, ja = span(a, start, end)
    ib, jb = span(b, start, end)
    return b[:ib] + a[ia:ja] + b[jb:]


b = graft(a, b, 'ATTN_SRC = r"""', '"""\n')
b = graft(a, b, "# muse_attention_decode split choices and launch flags\n", "\n_BND4_SMALL = True\n")
b = graft(a, b, "    occ8, headf = 0, False\n", "    _attn_mod().attn_run(")
ia = a.index("    _attn_mod().attn_run(")
ja = a.index("cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])\n", ia)
ib = b.index("    _attn_mod().attn_run(")
jb = b.index("cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])\n", ib)
b = b[:ib] + a[ia:ja] + b[jb:]
b = re.sub(r'"muse_layer_v\d+(_attn|_moe|_uk)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', b)
open(OUT, "w").write(b)
print("wrote", OUT, len(b))
