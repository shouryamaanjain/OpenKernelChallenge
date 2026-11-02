# LOCAL EXPERIMENT ONLY (never submit: contains inexact escape-free diagnostic twins): m=16 picks of unpooler / pooler /
# qkv + their SWE twins (code bit 37: one side warp applies all VE corrections, VEE off) + escape-free twins (bit 27).
#   python3 scratch/runs31/mk_swe_exp.py <src.py> <dst.py> <module>
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
B27, B37, B38 = 1 << 27, 1 << 37, 1 << 38
PICKS = {('unpooler', 16): [(2, 2, 4, 1, 4503874513668145), (2, 2, 4, 1, 4503874513666097)],
         ('pooler', 16): [(2, 2, 8, 1, 13519603573457009), (2, 2, 8, 1, 8388721)],
         ('qkv_gate', 16): [(2, 1, 4, 4, 13511073768457315), (2, 1, 4, 4, 274886345827)]}
KB = {'unpooler': 64, 'pooler': 128, 'qkv_gate': 128}
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
add = []
for key, ps in PICKS.items():
    new = []
    for (mt, st, wk, cs, code) in ps:
        kuc = KB[key[0]] // (cs * wk) if (code >> 5) & 1 else 0
        for c2 in (code, (code | B37) & ~B38 & ~(1 << 33), code | B27):
            if (c2 >> 33) & 1 and c2 & B37: continue
            t = (mt, st, wk, cs, kuc, c2)
            if t not in add: add.append(t)
            new.append(('rd', mt, st, wk, cs, c2))
    cd[key] = new
for key in list(cd):
    if key not in PICKS: cd[key] = cd[key][:1]
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'RDX({", ".join(map(str, t))})' for t in add), 1)
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(DST, {k: cd[k] for k in PICKS})
