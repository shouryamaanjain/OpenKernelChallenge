# Experiment build: <dst> = <src> + structural variants (WR / WK / ST) of each small-m bucket's top H200 codes
# (scratch/runs31/top_codes_v137.json), to re-test structures pruned before the UN2 / LEAN / VEE code bits existed.
#   python3 scratch/runs31/mk_struct_exp.py <src.py> <dst.py> <module> [bucket ...]   (bucket = layer:m)
import re, sys, ast, json
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
only = set(sys.argv[4:])
src = open(SRC).read()
KB = {'pooler': 128, 'qkv_gate': 128, 'o': 16, 'unpooler': 64}
top = json.load(open('scratch/runs31/top_codes_v137.json'))
WRB = 3 << 11
def wr_code(c, wr): return (c & ~WRB) | ({1: 0, 2: 1, 4: 2}[wr] << 11)
# (MT, ST, WK, CS, WR) variants per bucket
VAR_CTA = {   # fewer, bigger CTAs (launch overhead grows with CTA count: empty 512 x 256 +0.45 us vs 144 x 512)
    'o:1': [(1, 2, 8, 1, 4), (1, 2, 4, 1, 4)],
    'o:8': [(1, 2, 8, 1, 4), (1, 2, 4, 1, 4)],
    'qkv_gate:16': [(2, 1, 4, 4, 2), (2, 1, 4, 4, 4)],
}
VAR = {
    'pooler:1': [(1, 1, 16, 1, 2), (1, 1, 8, 1, 1), (1, 2, 16, 1, 1)],
    'pooler:8': [(1, 1, 8, 1, 2), (1, 2, 16, 1, 2)],
    'pooler:16': [(2, 2, 8, 1, 2), (2, 2, 16, 1, 1), (2, 1, 8, 1, 1)],
    'o:1': [(1, 2, 8, 1, 2), (1, 1, 8, 1, 1), (1, 2, 4, 1, 1)],
    'o:8': [(1, 2, 8, 1, 2), (1, 1, 8, 1, 1), (1, 2, 4, 1, 1)],
    'o:16': [(2, 4, 4, 1, 2), (2, 2, 4, 1, 4), (2, 2, 8, 1, 2)],
    'qkv_gate:8': [(1, 2, 16, 1, 1), (1, 1, 8, 1, 1)],
    'qkv_gate:1': [(1, 2, 16, 1, 1), (1, 1, 8, 1, 1)],
}
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
add, nt = [], 0
import os
for bk, vs in (VAR_CTA if os.environ.get('CTA_EXP') else VAR).items():
    if only and bk not in only: continue
    layer, m = bk.split(':'); m = int(m)
    for c in top[bk][:3]:
        code = c[5]
        if (code >> 24) & 1 or (code >> 37) & 1: continue        # no BQ / SWE bases
        for (mt, st, wk, cs, wr) in vs:
            if (KB[layer] % (cs * wk)) or (KB[layer] // (cs * wk)) < st: continue
            kuc = KB[layer] // (cs * wk) if (code >> 5) & 1 else 0
            cc = wr_code(code, wr)
            v = ('rd', mt, st, wk, cs, cc)
            if v in cd[(layer, m)]: continue
            t = (mt, st, wk, cs, kuc, cc)
            if t not in add: add.append(t)
            cd[(layer, m)] = list(cd[(layer, m)]) + [v]; nt += 1
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'RDX({", ".join(map(str, t))})' for t in add), 1)
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(DST, len(src.encode()), 'bytes; cands +', nt, 'RDX +', len(add))
