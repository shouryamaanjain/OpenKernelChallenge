# ACC2 (rd code bit 61 -> MX template bit 3, on a build with the UNR bits but WITHOUT TPL): the main loop's mma16816 of
# odd k16 steps accumulate into a second register set (acc2), even steps into acc; acc += acc2 before the CTA reduction.
# Halves the dependent MMA chain per unit (4 -> 2 + 2) for 4 MT RT extra registers; the probe_tq toy put the rd
# structure's mma cost at ~0.45 us on the H200 (qkv m=1, 16 warps/SM). Same FP32 sums in a different association
# (exact to FP32 rounding, like any split accumulation).
#   python3 scratch/runs32/mk_acc2.py <src.py> <dst.py> <module> "layer:m:(cand)" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 3) << 1)); }   // MX & 1: MX, & 2: UN4, & 4: UNF',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 3) << 1) | (((c >> 61) & 1) << 3)); }   // MX & 1: MX, & 2: UN4, & 4: UNF, & 8: ACC2')
sub1('''  float acc[RT][MT][4];''', '''  float acc[RT][MT][4];
  constexpr bool ACC2 = (MX & 8) != 0;   // odd k16 steps of the main loop accumulate into acc2 (see the main mma)
  float acc2[ACC2 ? RT : 1][ACC2 ? MT : 1][4];
#pragma unroll
  for (int r = 0; r < (ACC2 ? RT : 1); r++)
#pragma unroll
    for (int i = 0; i < (ACC2 ? MT : 1); i++) acc2[r][i][0] = acc2[r][i][1] = acc2[r][i][2] = acc2[r][i][3] = 0.f;''')
sub1('''          } else {
            mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
          }''', '''          } else if constexpr (ACC2) {
            if (st & 1) mma16816(acc2[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
            else mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
          } else {
            mma16816(acc[r][i], a[r] + 4 * st, b[i][2 * st], b[i][2 * st + 1]);
          }''')
sub1('''  float4* r4 = (float4*)red;
#pragma unroll
  for (int r = 0; r < RT; r++)''', '''  float4* r4 = (float4*)red;
  if constexpr (ACC2) {
#pragma unroll
    for (int r = 0; r < RT; r++)
#pragma unroll
      for (int i = 0; i < MT; i++) { acc[r][i][0] += acc2[r][i][0]; acc[r][i][1] += acc2[r][i][1]; acc[r][i][2] += acc2[r][i][2]; acc[r][i][3] += acc2[r][i][3]; }
  }
#pragma unroll
  for (int r = 0; r < RT; r++)''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, tup = spec.split(':', 2)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd' and not (c[5] >> 61) & 1, c
    key = (layer, int(m))
    assert c in cd[key], ('base not in bucket', key, c)
    base = [e for e in have if e[:4] == tuple(c[1:5]) and e[5] == c[5]]
    assert base, ('no RDX for', c)
    t = c[:5] + (c[5] | (1 << 61),)
    if t not in cd[key]: cd[key] = list(cd[key]) + [t]; added.append((key, t))
    e = base[0][:5] + (t[5],)
    if e not in have and e not in newx: newx.append(e)
s = s.replace(xl.group(0), xl.group(0) + ''.join(f' RDX({", ".join(str(v) for v in e)})' for e in newx), 1)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; ACC2 twins', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
