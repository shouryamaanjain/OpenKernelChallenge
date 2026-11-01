# v118 = v117b (VS + VEI/VEE twins) minus the wqx64 m=128 candidates (judge evidence: pooler m=128 wqx64 1.200 x3 vs
# lt 1.249 x56; the in-prepare tuner prefers wqx64 by ~0.2 us and picked it in v114b: judge 21.02 vs lt ~20.3)
import re, ast
s = open('scratch/runs31/sub_v117b.py').read()
k = s.index("\nCANDS = {"); e = s.index("\n}\n", k)
cd = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
n0 = sum(len(v) for v in cd.values())
cd = {kk: [c for c in v if c[0] != 'wqx64'] for kk, v in cd.items()}
# judge evidence (scratch/route_judge2.py): consistent losers when picked; each shape keeps a plain-VE fallback
DROP = {('pooler', 32): [('wq', 32, 1, 2, 12, 16, 1, 4, 1)],          # 1.479 x15 vs mq 1.496 x15
        ('unpooler', 1): [('r8', 32, 41)],                          # 1.809 x25 vs rd VEE 1.897 x5
        ('unpooler', 8): [('rd', 1, 2, 8, 4, 25778192485)],         # 1.801 x28 vs rd VEE 1.902 x12
        ('o', 8): [('rd', 1, 2, 8, 1, 12583141)]}                    # 1.324 x11 vs rd VEE 1.363 x12
for kk, dl in DROP.items():
    for c in dl:
        assert c in cd[kk], (kk, c)
    cd[kk] = [c for c in cd[kk] if c not in dl]
print("cands", n0, "->", sum(len(v) for v in cd.values()))
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
s, n = re.subn(r'load_inline\("muse_proj_(\w+)"', r'load_inline("muse_proj_v118"', s, count=1)
assert n == 1
open('scratch/runs31/sub_v118.py', 'w').write(s)
print(len(s))
