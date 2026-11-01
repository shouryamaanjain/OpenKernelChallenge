# m=32 rd MT=4 with multi-strip CTAs (WR) + cluster K split (CS): x traffic per SM ~4x lower than the old WR=1 / CS=1
# MT=4 candidates (H200 pooler m=32: 20.7 vs wq 18.9 "x traffic"). usage: python3 mk_m32rd.py <in> <out> <suffix>
import re, sys, ast
inp, outp, suf = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(inp).read()
RDX = [(4, 1, 4, 2, 16, 8392801), (4, 2, 4, 2, 16, 8392801), (4, 1, 4, 1, 16, 8392801), (4, 2, 4, 1, 16, 8392801),
       (4, 1, 2, 2, 16, 8394849), (4, 1, 8, 2, 8, 8390753)]
C = {('pooler', 32): [('rd', 4, 1, 4, 2, 8392801), ('rd', 4, 2, 4, 2, 8392801), ('rd', 4, 1, 8, 2, 8390753)],
     ('unpooler', 32): [('rd', 4, 1, 4, 1, 8392801), ('rd', 4, 2, 4, 1, 8392801), ('rd', 4, 1, 2, 2, 8394849)],
     ('qkv_gate', 32): [('rd', 4, 1, 8, 2, 8390753)]}
i = s.index("#define RD_XLIST ")
j = s.index("\n", i)
s = s[:j] + "".join(f" RDX{t}" for t in RDX) + s[j:]
k = s.index("\nCANDS = {"); e = s.index("\n}\n", k)
cd = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
for key, v in C.items():
    cd[key] = list(cd.get(key, [])) + [c for c in v if c not in cd.get(key, [])]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
s, n = re.subn(r'load_inline\("muse_proj_(\w+)"', r'load_inline("muse_proj_\1' + suf + '"', s, count=1)
assert n == 1
open(outp, "w").write(s)
print("wrote", outp, len(s))
