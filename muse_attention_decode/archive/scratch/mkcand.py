# Build a submission candidate from a base file with module-level flags set: mkcand.py BASE OUT MODNAME K=V [K=V ...]
import sys, re
base, out, mod = sys.argv[1:4]
s = open(base).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
for kv in sys.argv[4:]:
    k, v = kv.split("=", 1)
    pat = re.compile(r"^(" + re.escape(k) + r"\s*=\s*)([^#\n]*?)(\s*(#.*)?)$", re.M)
    hits = pat.findall(s)
    assert len(hits) == 1, (k, len(hits))
    s = pat.sub(lambda mm: mm.group(1) + v + (" " * max(1, len(mm.group(2)) - len(v) + 1) if mm.group(3) else "") + (mm.group(4) or ""), s, count=1)
open(out, "w").write(s)
print("wrote", out, [l for l in s.split("\n") if any(l.startswith(kv.split("=")[0] + " ") or l.startswith(kv.split("=")[0] + "=") for kv in sys.argv[4:])])
