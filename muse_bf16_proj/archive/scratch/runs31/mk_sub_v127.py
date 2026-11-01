# Build scratch/runs31/sub_v127.py = sub_v126 + qkv m=1 / m=8 cluster-pair rd (MT 1, ST 1, WK 8, CS 2: 288 CTAs x 8 warps,
# K halves summed in the pair; <= 24 warps on any SM instead of 32 on the 12 doubled SMs) built from the current picks'
# codes (8389221 VE+NE, 8389349 VE+NE+late esc) + UN2 / LEAN / UN2+LEAN twins. KUC 8 (128 / (8 x 2)).
import re, ast
SRC, DST, MOD = 'scratch/runs31/sub_v126.py', 'scratch/runs31/sub_v127.py', 'muse_proj_v127'
src = open(SRC).read()
U2, LN = 1 << 52, 1 << 53
ADD = {('qkv_gate', 1): ('rd', 1, 1, 8, 2, 8389221), ('qkv_gate', 8): ('rd', 1, 1, 8, 2, 8389349)}
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])) for e in ents}
newe = []
for base in ADD.values():
    for code in (base[5], base[5] | U2, base[5] | LN, base[5] | U2 | LN):
        if (('1', '1', '8', '2'), code) not in have:
            newe.append(f'RDX(1, 1, 8, 2, 8, {code})')
            have.add((('1', '1', '8', '2'), code))
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
for key, base in ADD.items():
    for code in (base[5], base[5] | U2, base[5] | LN, base[5] | U2 | LN):
        c = base[:5] + (code,)
        if c not in cd[key]:
            cd[key] = list(cd[key]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'RDX +', len(newe))
