# wq stagger (template ABL 4096: 250 ns, 8192: 500 ns; candidate field 13): the W producer issues its first W chunk,
# sleeps, then the rest of the early ring; the x producer likewise after x tile 0. The first chunk / tile of every CTA
# is then ahead of the other CTAs' later ring slots in the DRAM queues (the m=32 ring kernels start ~2 us late behind
# the initial burst and their consumers run only slightly faster than the stream). Twins of the given wq candidates as
# 14-field tuples (fields 9-12 zero = the base's defaults: no XPF, no RI, GS 0).
#   python3 scratch/runs32/mk_wqstag.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
STG = '((ABL & 4096) ? 250 : 0) + ((ABL & 8192) ? 500 : 0)'
sub1('''    if (!WC) for (int j = (p.ri && WE > 0) ? 1 : 0; j < WE && j < KBc / GW; j++) wload(j);''',
     '''    if (!WC) for (int j = (p.ri && WE > 0) ? 1 : 0; j < WE && j < KBc / GW; j++) {
      wload(j);
      if constexpr ((ABL & (4096 | 8192)) != 0) { if (j == 0) __nanosleep(''' + STG + '''); }   // stagger
    }''')
sub1('''    for (int j = 0; j < XE && j < KBc; j++) xload(j);''',
     '''    for (int j = 0; j < XE && j < KBc; j++) {
      xload(j);
      if constexpr ((ABL & (4096 | 8192)) != 0) { if (j == 0) __nanosleep(''' + STG + '''); }   // stagger
    }''')
sub1('''((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32) | (gs << 33))''',
     '''((ch[9] if len(ch) > 9 else 0) << 28) | (ri << 32) | (gs << 33) | (ch[13] if len(ch) > 13 else 0))''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
inst, added = [], []
for spec in sys.argv[4:]:
    layer, mm, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'wq' and len(c) == 9, c
    key = (layer, int(mm))
    assert c in cd[key], ('base not in bucket', key, c)
    dp = c[6] % 20 if c[6] % 20 else 2
    dp += 20 * (c[6] // 20)
    for bit in (4096, 8192):
        t = c + (0, 0, 0, 0, bit)
        if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
        e = f'WQLA({c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {bit}, {dp}, {c[7]})'
        if e not in inst: inst.append(e)
sub1('''  WQ_LIST(WQL)
#ifdef WQ_ABL''', '''  WQ_LIST(WQL)
  ''' + ' '.join(inst) + '''   // wq stagger twins (scratch/runs32/mk_wqstag.py)
#ifdef WQ_ABL''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; wq stagger twins', len(added), '; WQLA +', len(inst))
for k_, t in added: print('  ', k_, t)
