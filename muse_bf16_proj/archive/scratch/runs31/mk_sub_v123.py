# Build scratch/runs31/sub_v123.py = sub_v122 + UN2 / LEAN / UN2+LEAN twins of the unpooler m=16 rd candidates and the qkv m=8 alternates.
# H200 tuner picked on some node tonight but that had no twins: qkv m=1 8389221 (5 of 12 runs) and 137447342197 (SWE, 3),
# qkv m=16 8438883 (6), pooler m=16 274886295665 (2). Kernel code unchanged (v120 has UN2 / LEAN).
import re, ast
SRC, DST, MOD = 'scratch/runs31/sub_v122.py', 'scratch/runs31/sub_v123.py', 'muse_proj_v123'
src = open(SRC).read()
U2, LN = 1 << 52, 1 << 53
TW = (U2, LN, U2 | LN)
EXTRA = {('unpooler', 16): [('rd', 2, 2, 4, 1, 274886295601), ('rd', 2, 2, 4, 1, 274886297649), ('rd', 2, 2, 4, 1, 8388657), ('rd', 2, 2, 4, 1, 8390705)],
         ('qkv_gate', 8): [('rd', 1, 1, 16, 1, 274886296293), ('rd', 1, 1, 16, 1, 283476230885), ('rd', 1, 1, 16, 1, 8804691346149)]}
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe = []
for bl in EXTRA.values():
    for c in bl:
        b = have.get((tuple(str(v) for v in c[1:5]), c[5]))
        assert b, ('no RDX for', c)
        for bit in TW:
            e_ = f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {c[5] | bit})'
            if (tuple(str(v) for v in c[1:5]), c[5] | bit) not in have and e_ not in newe:
                newe.append(e_)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
n_add = 0
for key, bl in EXTRA.items():
    for base in bl:
        assert base in cd[key], (key, base)
        for bit in TW:
            tw = base[:5] + (base[5] | bit,)
            if tw not in cd[key]:
                cd[key] = list(cd[key]) + [tw]
                n_add += 1
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'RDX +', len(newe), 'twins', n_add)
