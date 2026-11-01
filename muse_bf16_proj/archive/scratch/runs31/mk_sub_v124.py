# Build scratch/runs31/sub_v124.py = sub_v123 + o m=32 rd (MT 4, XJ 2) candidate ('rd', 4, 1, 4, 1, 8391779) and its
# UN2 / LEAN / UN2+LEAN twins (pruned since v107 vs ol; re-offered now that LEAN covers XJ == 2 kernels).
import re, ast
SRC, DST, MOD = 'scratch/runs31/sub_v123.py', 'scratch/runs31/sub_v124.py', 'muse_proj_v124'
src = open(SRC).read()
U2, LN = 1 << 52, 1 << 53
base = ('rd', 4, 1, 4, 1, 8391779)
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
b = have[(('4', '1', '4', '1'), 8391779)]
newe = [f'RDX({b[0]}, {b[1]}, {b[2]}, {b[3]}, {b[4]}, {8391779 | bit})' for bit in (U2, LN, U2 | LN)]
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
cd[('o', 32)] = list(cd[('o', 32)]) + [base] + [base[:5] + (8391779 | bit,) for bit in (U2, LN, U2 | LN)]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src), cd[('o', 32)])
