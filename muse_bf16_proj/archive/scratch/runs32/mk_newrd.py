# Add rd candidates with a NEW (MT, ST, WK, S) shape (RDX instantiation + CANDS entry); kuc = KB / (S WK) is computed
# from the layer's K (64-wide k-blocks; unpooler m <= 8 is the 1024-row slice, same K).
#   python3 scratch/runs32/mk_newrd.py <src.py> <dst.py> <module> "layer:m:('rd', mt, st, wk, s, code)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
K = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd', c
    mt, st, wk, cs, code = c[1:6]
    KB = K[layer] // 64
    assert KB % (cs * wk) == 0, ('KB % (S WK)', c)
    kuc = KB // (cs * wk) if (code >> 5) & 1 else 0
    key = (layer, int(m))
    if c not in cd[key]: cd[key] = list(cd[key]) + [c]; added.append((key, c))
    e = (mt, st, wk, cs, kuc, code)
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; cands +', len(added), '; RDX +', len(newx))
for k_, t in added: print('  ', k_, t)
