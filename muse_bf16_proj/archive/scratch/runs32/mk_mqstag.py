# mq stagger (ABL 4096: 250 ns, 8192: 500 ns): the producer issues ring slot 0, sleeps, then the rest of the ring, so
# every CTA's first slot is ahead of the other CTAs' later slots in the DRAM queues ([mqtl] pooler m=32: first k-block
# 2.2 us "behind a ~21 MB initial burst" while the consumer then runs only ~5% faster than the stream: the late start is
# never made up). Same bytes and copies; twins ('mq', ..., ABL | 4096 / 8192) of the given mq candidates.
#   python3 scratch/runs32/mk_mqstag.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('''          } else {
            for (int q = 0; q < Q; q++) tma_2d(dst + CF::WSLOT + q * CF::XT, &xmap, (sg * Q + q) * 64, 0, bar_full + slot * 8);
          }
        }
      }''', '''          } else {
            for (int q = 0; q < Q; q++) tma_2d(dst + CF::WSLOT + q * CF::XT, &xmap, (sg * Q + q) * 64, 0, bar_full + slot * 8);
          }
        }
        if constexpr ((ABL & (4096 | 8192)) != 0) {   // stagger: slot 0 first, the rest of the ring later
          if (s == 0) __nanosleep(((ABL & 4096) ? 250 : 0) + ((ABL & 8192) ? 500 : 0));
        }
      }''')
m = re.search(r'^#define MQ_LIST\(X\) (.*)$', s, re.M)
have = set(re.findall(r'X\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', m.group(1)))
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
newx, added = [], []
for spec in sys.argv[4:]:
    layer, mm, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'mq' and not (c[7] & (4096 | 8192)), c
    key = (layer, int(mm))
    assert c in cd[key], ('base not in bucket', key, c)
    S_ = c[8] if len(c) > 8 else 1
    base_e = tuple(str(v) for v in (c[1], c[2], c[3], c[4], c[5], c[6], c[7], S_))
    assert base_e in have, ('no MQ_LIST entry for', c)
    for bit in (4096, 8192):
        t = c[:7] + (c[7] | bit,) + c[8:]
        if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
        e = (c[1], c[2], c[3], c[4], c[5], c[6], c[7] | bit, S_)
        if tuple(str(v) for v in e) not in have and e not in newx: newx.append(e)
s = s.replace(m.group(0), m.group(0) + ''.join(f' X({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; mq stagger twins', len(added), '; MQ_LIST +', len(newx))
for k_, t in added: print('  ', k_, t)
