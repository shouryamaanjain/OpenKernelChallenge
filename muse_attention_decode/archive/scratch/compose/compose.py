# Compose a submission from sub_v503.py (v498fl + G3_WS + G3_W128: every knob of tonight's A/Bs) with chosen knob values.
# usage: python3 compose.py [--base=sub_v507.py] sub_v505.py G3_W128=False LEAN_V1S_VAR=3 ...   (values are Python literals)
import re, sys, ast
base = "/home/ubuntu/okc-work/muse_attention_decode/sub_v503.py"
args = sys.argv[1:]
if args[0].startswith("--base="):   # e.g. --base=sub_v507.py (TLB warm-up options)
    base = "/home/ubuntu/okc-work/muse_attention_decode/" + args[0].split("=", 1)[1]
    args = args[1:]
out = args[0]
s = open(base).read()
for kv in args[1:]:
    k, v = kv.split("=", 1)
    ast.literal_eval(v)
    pat = re.compile(r"^(" + re.escape(k) + r" *= *)([^#\n]*?)( *#.*)?$", re.M)
    m = list(pat.finditer(s))
    assert len(m) >= 1, f"knob {k} not found"
    mm = m[-1]   # the last assignment wins at import
    s = s[:mm.start()] + mm.group(1) + v + (mm.group(3) or "") + s[mm.end():]
    print(f"{k} = {v}  (line {s[:mm.start()].count(chr(10)) + 1})")
name = re.sub(r"\W", "", out.split("/")[-1].replace(".py", "").replace("sub_", ""))
s, n = re.subn(r'load_inline\("muse_attn_v5\d\d"', f'load_inline("muse_attn_{name}"', s)
assert n == 1
open(out, "w").write(s)
print("wrote", out, len(s), "bytes, module", f"muse_attn_{name}")
