# v165 = <src> + o m=32 OCC twins with X3 (ABL 1024: the slot's Q x tiles in ONE 3D copy): ('mq', 4, 1, 4, 2, 4, 1, 132352)
# (A3 + X3) and ('mq', 4, 1, 4, 2, 4, 1, 66816) (MINB 2 + X3). Why: TMA keeps ~8 bulk copies in flight per SM
# (scratch/runs34/tmacap.py); the OCC picks issue 3 copies per 14 KB slot from 3 CTAs per SM; X3 makes it 2.
#   python3 scratch/runs34/mk_mqx3occ.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
m = re.search(r"#define MQ_LIST\(X\) (X\(.*\))\n", s)
assert m
add = " X(4, 1, 4, 2, 4, 1, 132352, 1) X(4, 1, 4, 2, 4, 1, 66816, 1)"
s = s.replace(m.group(0), "#define MQ_LIST(X) " + m.group(1) + add + "\n", 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for c in [('mq', 4, 1, 4, 2, 4, 1, 132352), ('mq', 4, 1, 4, 2, 4, 1, 66816)]:
    if c not in cd[('o', 32)]: cd[('o', 32)] = list(cd[('o', 32)]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
i = s.index("\nTUNE_MARGIN = "); j = s.index("\n", i + 1)
s = s[:i] + "\nTUNE_MARGIN = 0.1   # v165: v164 + o m=32 OCC X3 twins (mk_mqx3occ.py)" + s[j:]
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'o m=32:', cd[('o', 32)])
