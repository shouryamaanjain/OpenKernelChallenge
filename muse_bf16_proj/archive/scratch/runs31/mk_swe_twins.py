# Add SWE twins (rd code bit 37: VE corrections by one side warp; VEP (bit 22) / VEI (bit 33) cleared) of the recent
# H200 rd picks at pooler / o / unpooler m = 1 / 8 / 16 (qkv has its own SWE + BQ candidates).
#   python3 scratch/runs31/mk_swe_twins.py <src.py> <dst.py> <module>
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
PICKS = {('pooler', 1): [13511073768407781, 274886296293], ('pooler', 8): [9007474141038821, 274886297829],
         ('pooler', 16): [13519603573457009], ('o', 1): [9007474145231077, 274890490085], ('o', 8): [13511073772601573, 274890490085],
         ('o', 16): [274886299745, 13511073768411233], ('unpooler', 1): [274890489957, 13511073772601445],
         ('unpooler', 8): [274890489957, 13511073772601445], ('unpooler', 16): [4503874513666097, 4503599635761201]}
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {(e[:4], int(e[5])): e for e in ents}
newe, added = [], []
for key, codes in PICKS.items():
    for code in codes:
        base = [c for c in cd[key] if c[0] == 'rd' and len(c) > 5 and c[5] == code]
        if not base:
            continue
        c = base[0]
        if not (code >> 23) & 1:            # needs VE records
            continue
        sw = (code | (1 << 37)) & ~(1 << 22) & ~(1 << 33)
        b_ = have.get((tuple(str(v) for v in c[1:5]), code))
        if not b_:
            continue
        e_ = f'RDX({b_[0]}, {b_[1]}, {b_[2]}, {b_[3]}, {b_[4]}, {sw})'
        if e_ not in newe and e_ not in xl.group(0):
            newe.append(e_)
        tw = c[:5] + (sw,)
        if tw not in cd[key]:
            cd[key] = list(cd[key]) + [tw]
            added.append((key, tw))
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(newe), 1)
k0 = src.index("\nCANDS = {")
e0 = src.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; SWE twins', len(added), 'RDX +', len(newe))
for a in added: print(' ', a)
