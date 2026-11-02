# Experiment build: <dst> = <src> + unpooler slice (m=1 / 8) candidates on other K splits: (1, 2, 32, 1) (64 CTAs x 32
# warps, no cluster reduction) and (1, 2, 16, 2) (128 CTAs, cluster pairs) with the codes of the current (1, 2, 8, 4) cands.
#   python3 scratch/runs31/mk_slice_exp.py <src.py> <dst.py> <module>
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
add, nt = [], 0
# the top codes of the H200 tuner (v137bqx: m=1 picks 13511073772601445 / 274890489957 / 9007474145230949, m=8 274890489957 / 13511073772601445 / 4503874517860453)
KEEP = {1: {13511073772601445, 274890489957, 9007474145230949}, 8: {274890489957, 13511073772601445, 4503874517860453}}
for key in (('unpooler', 1), ('unpooler', 8)):
    for c in list(cd[key]):
        if not (c[0] == 'rd' and tuple(c[1:5]) == (1, 2, 8, 4) and c[5] in KEEP[key[1]]):
            continue
        for wk, cs in ((32, 1), (16, 2)):
            t = (1, 2, wk, cs, 2, c[5])
            if t not in add: add.append(t)
            v = ('rd', 1, 2, wk, cs, c[5])
            if v not in cd[key]: cd[key] = list(cd[key]) + [v]; nt += 1
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'RDX({", ".join(map(str, t))})' for t in add), 1)
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(DST, len(src.encode()), 'bytes; cands +', nt, 'RDX +', len(add))
