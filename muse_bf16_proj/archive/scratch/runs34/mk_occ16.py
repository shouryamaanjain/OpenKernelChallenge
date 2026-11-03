# exp43 = v149 (mq OCC launch bounds already in) + OCC family A twins at m = 16 (MT 2: 32-row CTAs, 3 per SM)
#   python3 scratch/runs34/mk_occ16.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
assert "(ABL & 131072) ? 3 : ((ABL & 65536) ? 2 : 1)" in s, "needs the mq OCC launch bounds (mk_mqocc.py)"
A3 = 256 + 131072
INST = [(2, 1, 4, 2, 4, 1, A3, 1), (2, 1, 4, 2, 4, 1, A3, 2)]
m_ = re.search(r"#define MQ_LIST\(X\) (X\(.*\))\n", s)
s = s.replace(m_.group(0), "#define MQ_LIST(X) " + m_.group(1) + " " + " ".join(f"X{t}" for t in INST) + "\n", 1)
k0 = s.index("\nCANDS = {"); e0c = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0c + 2])
add = {('o', 16): [('mq', 2, 1, 4, 2, 4, 1, A3)], ('unpooler', 16): [('mq', 2, 1, 4, 2, 4, 1, A3)],
       ('pooler', 16): [('mq', 2, 1, 4, 2, 4, 1, A3, 2)], ('qkv_gate', 16): [('mq', 2, 1, 4, 2, 4, 1, A3, 2)]}
for key, cs in add.items():
    for c in cs:
        if c not in cd[key]: cd[key] = list(cd[key]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0c + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; m16 OCC cands', sum(len(v) for v in add.values()))
