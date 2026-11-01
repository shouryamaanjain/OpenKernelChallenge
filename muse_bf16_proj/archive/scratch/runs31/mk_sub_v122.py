# Build scratch/runs31/sub_v122.py = sub_v121 + LEAN for XJ == 2 kernels (qkv m=16 picks): the just-in-time x load at the
# start of each step comes from a running pointer (unit 0, + 64 per step) instead of xl + trow + n * 64, and load_n
# skips its x part when XJ != 0. Until now LEAN was gated to XJ == 0, so the qkv m=16 LEAN twins were base-identical.
import re
SRC, DST, MOD = 'scratch/runs31/sub_v121.py', 'scratch/runs31/sub_v122.py', 'muse_proj_v122'
src = open(SRC).read()
a = src.index('namespace rd {')
b = src.index('}  // namespace rd', a)
rd = src[a:b]


def sub1(old, new, cnt=1):
    global rd
    assert rd.count(old) == cnt, (rd.count(old), old[:120])
    rd = rd.replace(old, new)


sub1('''  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !AB_NOX;''',
     '''  constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && (XJ == 0 || XJ == 2) && !AB_NOX;''')
sub1('''  const __nv_bfloat16* xrn = xl + (size_t)ST * 64;''',
     '''  const __nv_bfloat16* xrn = xl + (size_t)ST * 64;
  const __nv_bfloat16* xcr = xl;   // LEAN with XJ == 2: the current step's x (unit 0, + 64 per step)''')
sub1('''#pragma unroll
    for (int i = 0; i < MT; i++) {
      const __nv_bfloat16* q = xrn + trow[i];
      xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
    }
    xrn += 64;
  };''', '''    if constexpr (!XJ) {
#pragma unroll
      for (int i = 0; i < MT; i++) {
        const __nv_bfloat16* q = xrn + trow[i];
        xv[slot][i][0] = ldx(q); xv[slot][i][1] = ldx(q + 8);
      }
      xrn += 64;
    }
  };''')
sub1('''    if constexpr (XJ == 2 || (XJ == 3 && !NE)) loadx(0, n);''',
     '''    if constexpr (LEAN && XJ == 2) {
#pragma unroll
      for (int i = 0; i < MT; i++) { const __nv_bfloat16* q = xcr + trow[i]; xv[0][i][0] = ldx(q); xv[0][i][1] = ldx(q + 8); }
      xcr += 64;
    } else if constexpr (XJ == 2 || (XJ == 3 && !NE)) loadx(0, n);''')
src = src[:a] + rd + src[b:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src))
