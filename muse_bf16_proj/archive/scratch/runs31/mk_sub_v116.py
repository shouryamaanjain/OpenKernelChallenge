# Build scratch/runs31/sub_v116vei.py = sub_v114b + VEI + VEE twins (code bits 33 + 38: the warp's escape records ride
# inline right after its unit 0, the VE correction runs right after unit 0) of the VEE / VE picks at m = 1 / 8 for
# pooler, qkv, o, unpooler (VEP removed where set: VEI excludes it).
import ast
src = open('scratch/runs31/sub_v114b.py').read()
src = src.replace('load_inline("muse_proj_v114b"', 'load_inline("muse_proj_v116vei"', 1)
assert 'muse_proj_v116vei' in src
VEI, VEE, VE, VEP = 1 << 33, 1 << 38, 1 << 23, 1 << 22
targets = {('pooler', 1): ((1, 1, 16, 1), 8, 274886296293), ('pooler', 8): ((1, 1, 16, 1), 8, 274886297829),
           ('qkv_gate', 1): ((1, 1, 16, 1), 8, 274886296165), ('qkv_gate', 8): ((1, 1, 16, 1), 8, 274886296293),
           ('o', 1): ((1, 2, 8, 1), 2, 274890490085), ('o', 8): ((1, 2, 8, 1), 2, 274890490085),
           ('unpooler', 1): ((1, 2, 8, 4), 2, 274890489957), ('unpooler', 8): ((1, 2, 8, 4), 2, 274890489957)}
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
rdx = set()
for key, (geo, kuc, code) in targets.items():
    c = ((code & ~VEP) | VEI | VEE | VE)
    ch = ('rd',) + geo + (c,)
    if ch not in cd[key]:
        cd[key] = list(cd[key]) + [ch]
    rdx.add(f'RDX({geo[0]}, {geo[1]}, {geo[2]}, {geo[3]}, {kuc}, {c})')
src = src.replace('#define RD_XLIST ', '#define RD_XLIST ' + ' '.join(sorted(rdx)) + ' ', 1)
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
open('scratch/runs31/sub_v116vei.py', 'w').write(src)
print(len(src), sorted(rdx))
