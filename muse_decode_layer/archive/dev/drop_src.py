"""Blank named raw-string source blocks (NAME = r\"\"\"...\"\"\") in a probe file whose loads never build them.
usage: python dev/drop_src.py FILE NAME[,NAME...]"""
import re, sys
f, names = sys.argv[1], sys.argv[2].split(",")
s = open(f).read()
Q = '"' * 3
for nm in names:
    m = re.search(r'^' + nm + r'\s*=\s*r?' + Q, s, re.M)
    assert m, nm
    e = s.index(Q, m.end())
    s = s[:m.end()] + "// " + nm + " dropped: probe loads never build it\n" + s[e:]
compile(s, f, "exec")
open(f, "w").write(s)
print(f, len(s.encode()), "bytes")
