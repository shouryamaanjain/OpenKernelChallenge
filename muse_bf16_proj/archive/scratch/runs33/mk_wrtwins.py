# rd WR twins (strips per CTA, code bits 11-12: WR = 2 / 4 -> half / quarter of the CTAs): for the given rd candidates
# add the WR variants to their bucket and the RDX instantiations to RD_XLIST (same MT / ST / WK / CS / KUC).
#   python3 scratch/runs33/mk_wrtwins.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
KBL = {"qkv_gate": 128, "o": 16, "pooler": 128, "unpooler": 64, "router": 128}
m_ = re.search(r'#define RD_XLIST (.*)\n', s)
xl = m_.group(1)
added, inst = [], []
for spec in sys.argv[4:]:
    layer, mm, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    key = (layer, int(mm))
    assert c[0] == 'rd' and c in cd[key] and ((c[5] >> 11) & 3) == 0, (key, c)
    kuc = KBL[layer] // (c[3] * c[4]) if (c[5] >> 5) & 1 else 0
    for wrb in (1, 2):
        t = c[:5] + (c[5] | (wrb << 11),)
        if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
        e = f"RDX({c[1]}, {c[2]}, {c[3]}, {c[4]}, {kuc}, {t[5]})"
        if e not in xl and e not in inst: inst.append(e)
s = s.replace(m_.group(0), '#define RD_XLIST ' + xl + (' ' + ' '.join(inst) if inst else '') + '\n', 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; added', len(added), 'twins; RDX +', len(inst))
for k_, t in added: print('  ', k_, t)
