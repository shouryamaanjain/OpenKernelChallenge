# Make a submission file from a base with top-level flag overrides: python3 setflags.py base.py out.py NAME=VALUE ... [tag=NAME]
# (each NAME must have exactly one top-level "NAME = ..." line; the module name gets the tag so builds do not collide)
import re, sys
base, out = sys.argv[1], sys.argv[2]
s = open(base).read()
tag = None
for a in sys.argv[3:]:
    k, v = a.split("=", 1)
    if k == "tag": tag = v; continue
    pat = re.compile(r"^" + re.escape(k) + r"\s*=\s*[^#\n]*?(\s*#.*)?$", re.M)
    m = pat.findall(s)
    assert len(m) == 1, (k, len(m))
    s = pat.sub(lambda mm: f"{k} = {v}" + (mm.group(1) or ""), s, count=1)
if tag:
    m = re.findall(r'load_inline\("(muse_attn_[^"]+)"', s)
    assert len(set(m)) == 1, m
    s = s.replace(f'"{m[0]}"', f'"muse_attn_{tag}"')
open(out, "w").write(s)
print("wrote", out, len(s))
