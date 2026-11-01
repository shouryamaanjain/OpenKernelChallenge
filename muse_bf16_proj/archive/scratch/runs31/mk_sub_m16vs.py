# m=16 escape twins: VS (code bit 43 + VEI 33 + VE 23) and VEI+VEE (33 + 38 + 23) of the m=16 rd picks (pooler, qkv, o),
# as v117b did for m=1/8. usage: python3 mk_sub_m16vs.py <in> <out> <module>
import ast, re, sys
inp, outp, mod = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(inp).read()
B = {('pooler', 16): (2, 2, 8, 1, 16, 8388721), ('qkv_gate', 16): (2, 1, 4, 4, 8, 8438883), ('o', 16): (2, 4, 4, 1, 4, 8392801)}
VS = lambda c: (c & ~((1 << 38) | (1 << 22) | (1 << 34) | (1 << 37))) | (1 << 23) | (1 << 33) | (1 << 43)
VV = lambda c: (c & ~(1 << 34)) | (1 << 33) | (1 << 38) | (1 << 23)
k = src.index("\nCANDS = {"); e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
rdx = []
for key, (mt, stg, wk, cs, kuc, code) in B.items():
    for f in (VS, VV):
        c = f(code)
        rdx.append(f"RDX({mt}, {stg}, {wk}, {cs}, {kuc}, {c})")
        t = ('rd', mt, stg, wk, cs, c)
        if t not in cd[key]:
            cd[key] = list(cd[key]) + [t]
i = src.index("#define RD_XLIST "); j = src.index("\n", i)
src = src[:j] + " " + " ".join(r for r in rdx if r not in src[i:j]) + src[j:]
k = src.index("\nCANDS = {"); e = src.index("\n}\n", k)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
src, n = re.subn(r'load_inline\("muse_proj_(\w+)"', f'load_inline("muse_proj_{mod}"', src, count=1)
assert n == 1
open(outp, 'w').write(src)
print(len(src), rdx)
