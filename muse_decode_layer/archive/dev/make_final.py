"""Bake knob values into a layer file for submission: python make_final.py BASE.py OUT.py KNOB=VALUE ...
Replaces '_KNOB = int(os.environ.get(...))' or '_KNOB = <literal>' lines with the given literal; keeps the first line
('# okc: problem=muse_decode_layer') if OUT is submission.py."""
import re, sys
base, out = sys.argv[1], sys.argv[2]
s = open(base).read()
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    pat = re.compile(r"^(" + re.escape(k) + r") = [^\n#]*?(\s*#.*)?$", re.M)
    n = len(pat.findall(s))
    assert n == 1, (k, n)
    s = pat.sub(lambda m: f"{m.group(1)} = {v}" + (("   " + m.group(2).strip()) if m.group(2) else ""), s)
    print(f"{k} = {v}")
if not s.startswith("# okc: problem=muse_decode_layer"):
    s = "# okc: problem=muse_decode_layer\n" + s
open(out, "w").write(s)
print("wrote", out, len(s), "bytes")
