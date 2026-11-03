# Add rd twins = base code | extra bits, on a build whose rd kernel already decodes those bits (e.g. exp24: 58 MX,
# 59-60 UNR, 61 ACC2, 62 EF); adds the RDX instantiations (same MT, ST, WK, S, KUC as the base) and the CANDS entries.
#   python3 scratch/runs32/mk_bits.py <src.py> <dst.py> <module> "layer:m:(cand):bit+bit+..." [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
UN2B, PEELB = 1 << 52, 1 << 57
for spec in sys.argv[4:]:
    layer, m, rest = spec.split(':', 2)
    tup, bits = rest.rsplit(':', 1)
    c = ast.literal_eval(tup)
    key = (layer, int(m))
    assert c[0] == 'rd' and c in cd[key], ('base not in bucket', key, c)
    KB = {"qkv_gate": 8192, "o": 1024, "pooler": 8192, "unpooler": 4096, "router": 8192}[layer] // 64
    kuc_ = KB // (c[4] * c[3]) if (c[5] >> 5) & 1 else 0   # this layer's unit count (codes can be shared across layers)
    base = [e for e in have if e[:4] == tuple(c[1:5]) and e[5] == c[5] and e[4] == kuc_]
    assert base, ('no RDX for', c, 'kuc', kuc_)
    code = c[5]
    for b in bits.split('+'):
        b = int(b)
        if b in (59, 60): code &= ~(UN2B | PEELB)   # UNR replaces the base's loop shape
        code |= 1 << b
    t = c[:5] + (code,)
    if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
    e = base[0][:5] + (code,)
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; twins', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
