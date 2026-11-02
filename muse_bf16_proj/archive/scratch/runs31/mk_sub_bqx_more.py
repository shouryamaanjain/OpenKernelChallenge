# Build <dst> = <src: sub_v141t.py (TL2 + BQX4 code present)> + more BQ / BQX twins at qkv m=1 / 8 for an H200 window that
# showed BQX winning: TL2 twins (code bit 25: the main warps' last unit loads one step early) of every VE-based BQ
# candidate (BQX3 and BQX4), optionally (--st2) ST = 2 versions of the VE-based BQX3 U2L candidates.
#   python3 scratch/runs31/mk_sub_bqx_more.py <src.py> <dst.py> <module> [--st2]
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
B24, B25, B26, B37 = 1 << 24, 1 << 25, 1 << 26, 1 << 37
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
allrdx = {tuple(int(v) for v in e) for e in re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', src)}
add, nt = [], 0
for key in (('qkv_gate', 1), ('qkv_gate', 8)):
    for c in list(cd[key]):
        if not (c[0] == 'rd' and c[1] == 1 and c[2] == 1 and (c[5] & B24) and not (c[5] & B37) and not (c[5] & B25)):
            continue
        variants = [c[:5] + (c[5] | B25,)]
        if '--st2' in sys.argv and not (c[5] & B26):
            variants.append(('rd', 1, 2) + c[3:5] + (c[5],))
        for v in variants:
            t = (v[1], v[2], v[3], v[4], 8, v[5])
            if t not in allrdx and t not in add:
                add.append(t)
            if v not in cd[key]:
                cd[key] = list(cd[key]) + [v]; nt += 1
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'RDX({t[0]}, {t[1]}, {t[2]}, {t[3]}, {t[4]}, {t[5]})' for t in add), 1)
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; twins', nt, 'RDX +', len(add))
