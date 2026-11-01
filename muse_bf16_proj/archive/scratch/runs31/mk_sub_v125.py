# Build scratch/runs31/sub_v125.py = sub_v124 + UN2 / LEAN / UN2+LEAN twins (rd code bits 52 / 53) of EVERY rd candidate at
# m = 1 / 8 / 16 that has none yet (34 bases): the v124 check found a 0.3 us qkv m=8 win in an alternate's UN2 twin.
import re, ast, sys
SRC, DST, MOD = 'scratch/runs31/sub_v124.py', 'scratch/runs31/sub_v125.py', 'muse_proj_v125'
TWS = [int(x) for x in sys.argv[1].split(',')] if len(sys.argv) > 1 else [1 << 52, 1 << 53, (1 << 52) | (1 << 53)]
src = open(SRC).read()
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e_[:4], int(e_[5])): e_ for e_ in ents}
newe, n_add = [], 0
for key in sorted(cd):
    if key[1] not in (1, 8, 16):
        continue
    codes = {c[5] for c in cd[key] if c[0] == 'rd'}
    for c in list(cd[key]):
        if c[0] != 'rd' or (c[5] >> 52) & 3 or (c[5] | (1 << 53)) in codes:
            continue
        b = have.get((tuple(str(v) for v in c[1:5]), c[5]))
        assert b, ('no RDX for', c)
        for bit in TWS:
            tw = c[:5] + (c[5] | bit,)
            if tw not in cd[key]:
                cd[key] = list(cd[key]) + [tw]
                n_add += 1
            kk = (tuple(str(v) for v in c[1:5]), c[5] | bit)
            if kk not in have:
                have[kk] = b
                newe.append(f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {c[5] | bit})')
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), 'twins', n_add, 'RDX +', len(newe), 'cands', sum(len(v) for v in cd.values()))
