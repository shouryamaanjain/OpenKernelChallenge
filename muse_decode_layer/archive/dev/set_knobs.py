"""Set knob defaults in a layer file: python dev/set_knobs.py in.py out.py 'NAME=VALUE,...'
Handles `NAME = int(os.environ.get("MUSE_X", "D"))` (replaces D) and `NAME = <literal>   # ...` (replaces the literal).
Prints each change; fails if a knob is not found exactly once."""
import re, sys
src, out, spec = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
for kv in spec.split(","):
    name, val = kv.split("=", 1)
    pat_env = re.compile(r'^(' + re.escape(name) + r' = (?:int|float)\(os\.environ\.get\("[A-Z0-9_]+", ")([^"]*)(".*)$', re.M)
    m = list(pat_env.finditer(s))
    if len(m) == 1:
        old = m[0].group(0)
        new = m[0].group(1) + val + m[0].group(3)
        s = s.replace(old, new, 1)
        print(f"{name}: env default {m[0].group(2)} -> {val}")
        continue
    pat_lit = re.compile(r'^(' + re.escape(name) + r' = )([^#\n]+?)(\s*(#.*)?)$', re.M)
    m = list(pat_lit.finditer(s))
    assert len(m) == 1, (name, len(m))
    old = m[0].group(0)
    new = m[0].group(1) + val + m[0].group(3)
    s = s.replace(old, new, 1)
    print(f"{name}: {m[0].group(2).strip()} -> {val}")
compile(s, out, "exec")
open(out, "w").write(s)
print("wrote", out, len(s.encode()))
