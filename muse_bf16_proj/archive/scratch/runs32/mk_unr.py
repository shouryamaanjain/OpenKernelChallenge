# UNR (rd code bits 59-60 -> MX template bits 1-2): deeper unrolling of the compile-time KUC unit loop of the main warps.
# MX & 2 = UN4 (#pragma unroll 4, needs (KUC / ST) % 4 == 0), MX & 4 = UNF (the whole KUC loop unrolled). Same loads,
# same pipeline (ST), only the scheduling window of ptxas grows; MX & 1 keeps meaning the qkv MX strips. The twins
# replace a base's UN2 / PEEL / plain loop shape (UN2 and PEEL bits are cleared, LEAN / VE / BQ / SWE etc. are kept).
#   python3 scratch/runs32/mk_unr.py <src.py> <dst.py> <module> "layer:m:(cand):un4|unf" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)((c >> 58) & 1); }',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 3) << 1)); }   // MX & 1: MX, & 2: UN4, & 4: UNF')
sub1('''  if constexpr (MX) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''', '''  if constexpr (MX & 1) {
    static_assert(MT == 1 && WK == 16 && KUC == 8''')
sub1('''  constexpr bool TL2 = (OPT & 256) && ST == 1 && CP == 0 && KUC >= 3 && !F11 && !EH && !MINI && !MWX && (XJ == 0 || XJ == 2);''',
     '''  constexpr bool TL2 = (OPT & 256) && ST == 1 && CP == 0 && KUC >= 3 && !F11 && !EH && !MINI && !MWX && (XJ == 0 || XJ == 2);
  // UNR (code bits 59-60 -> MX & 2 / MX & 4): the KUC unit loop unrolled by 4 / completely (main warps)
  constexpr bool UN4 = (MX & 2) && KUC > 0 && (KUC / ST) % 4 == 0;
  constexpr bool UNF = (MX & 4) && KUC > 0;
  static_assert(!((MX & 2) && !UN4 && !TL2), "UN4: (KUC / ST) % 4 == 0");''')
# TL2's own loop (KUC - 2 single steps, unrolled by 2) gets the same choice
sub1('''#pragma unroll 2
        for (int n0 = 0; n0 < KUC - 2; n0++) {
          step(0, n0, true);   // issues unit n0 + 1's loads
          if constexpr (VEE) { if (n0 == 0) ve_pass(); }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }''', '''#define RD_TL2_BODY                                                                                                    \
          step(0, n0, true);   /* issues unit n0 + 1's loads */                                                        \
          if constexpr (VEE) { if (n0 == 0) ve_pass(); }                                                               \
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        if constexpr (UNF) {
#pragma unroll
          for (int n0 = 0; n0 < KUC - 2; n0++) { RD_TL2_BODY }
        } else if constexpr ((MX & 2) != 0) {
#pragma unroll 4
          for (int n0 = 0; n0 < KUC - 2; n0++) { RD_TL2_BODY }
        } else {
#pragma unroll 2
          for (int n0 = 0; n0 < KUC - 2; n0++) { RD_TL2_BODY }
        }
#undef RD_TL2_BODY''')
sub1('''    } else if constexpr (UN2) {
      if (!mw) {
#pragma unroll 2
        for (int n0 = 0; n0 < KUC; n0 += ST) {''', '''    } else if constexpr (UNF) {
      if (!mw) {
#pragma unroll
        for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
          for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }
      }
    } else if constexpr (UN4) {
      if (!mw) {
#pragma unroll 4
        for (int n0 = 0; n0 < KUC; n0 += ST) {
#pragma unroll
          for (int s = 0; s < ST; s++) { step(s, n0 + s); if constexpr (VEE) { if (n0 + s == 0) ve_pass(); } }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }
      }
    } else if constexpr (UN2) {
      if (!mw) {
#pragma unroll 2
        for (int n0 = 0; n0 < KUC; n0 += ST) {''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
UN2B, PEELB = 1 << 52, 1 << 57
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, rest = spec.split(':', 2)
    tup, kind = rest.rsplit(':', 1)
    c = ast.literal_eval(tup)
    assert c[0] == 'rd' and not (c[5] >> 59) & 3, c
    key = (layer, int(m))
    assert c in cd[key], ('base not in bucket', key, c)
    bit = {'un4': 1 << 59, 'unf': 1 << 60}[kind]
    t = c[:5] + ((c[5] & ~(UN2B | PEELB)) | bit,)
    base = [e for e in have if e[:4] == tuple(c[1:5]) and e[5] == c[5]]
    assert base, ('no RDX for', c)
    assert base[0][4] > 0, ('needs a compile-time unit count (KUC)', c)
    if kind == 'un4' and not (c[5] >> 25) & 1: assert (base[0][4] // c[2]) % 4 == 0, ('UN4 needs (KUC / ST) % 4 == 0', c, base[0][4])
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
print(SRC, '->', DST, len(s.encode()), 'bytes; UNR twins', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
