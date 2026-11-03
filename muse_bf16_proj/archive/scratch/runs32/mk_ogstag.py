# og stagger (template ABL 4096: 250 ns, 8192: 500 ns; candidate field 6): og's producer requests its first STG stages
# (W tile + x tile each) at t = 0 - for o m=128 STG 8 = half of K, ~24 MB over the grid - so stage 0 lands only when
# that whole burst has been served. With the stagger, stage 0 goes out alone and the rest SG ns later. Twins
# ('og', NT, NWG, KQ, STG, WP, ABL) of the given og candidates.
#   python3 scratch/runs32/mk_ogstag.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('''      } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
      if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
    }''', '''      } else tma_2d_h(dst, &wmap, s * 64, lr0, bar, pol);
      if (CL == 1) tma_2d(dst + GG::WT, &xmap, s * 64, t0, bar);
      if constexpr ((abl & (4096 | 8192)) != 0) {   // stagger: stage 0 first, the rest of the ring later
        if (s == 0) __nanosleep(((abl & 4096) ? 250 : 0) + ((abl & 8192) ? 500 : 0));
      }
    }''')
sub1('''        ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], 0, 1, 1)''',
     '''        ext.og_run(st[layer + "_ogpk"] if ch[5] else st[layer], x, out, ch[1], ch[2], ch[3], ch[4], ch[5], st["nodbg"], ch[6] if len(ch) > 6 else 0, 1, 1)''')
m = re.search(r'^#define OG_LIST (.*)$', s, re.M)
have = re.findall(r'OGL\(([^)]*)\)', m.group(1))
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
newx, added = [], []
for spec in sys.argv[4:]:
    layer, mm, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'og' and len(c) == 6, c
    key = (layer, int(mm))
    assert c in cd[key], ('base not in bucket', key, c)
    base_e = f'{c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, 0, 1, 1'
    assert base_e in have, ('no OG_LIST entry', c)
    for bit in (4096, 8192):
        t = c + (bit,)
        if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
        e = f'{c[1]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {bit}, 1, 1'
        if e not in have and e not in newx: newx.append(e)
s = s.replace(m.group(0), m.group(0) + ''.join(f' OGL({e})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; og stagger twins', len(added), '; OGL +', len(newx))
for k_, t in added: print('  ', k_, t)
