# TPL2 = TPL on rd code bits 44-45 -> MX template bits 5-6, for builds whose code_mx already maps bits 58-62 (exp23-25:
# MX, UNR, ACC2, EF). Same kernel change as mk_tpl.py (bits 61-62 there).
# TPL (rd code bits 61-62 -> MX template bits 3-4): LATE tail prefetch. When a main warp reaches unit KUC - TN - 2 its
# lanes issue prefetch.global.L2::evict_last for their pieces of its last TN units (v1 used one cp.async.bulk.prefetch.L2
# per unit from lane 0: H100 +1.7..2.8 us on pooler m=1/8 - the bulk prefetches queue behind the SM's single TMA issuer) (TN = 2 / 3 / 4 for modes 1 / 2 / 3), so the
# stream's tail keeps more requests in the DRAM queues while the other CTAs finish (the H200 timelines show the median
# CTA ending on the DRAM-bound line and the last ones 0.4-0.8 us later = the DRAM under-fed in the tail). TPF (Nov 2)
# prefetched the same units at kernel start and lost (those bytes then compete with the start of the stream). Same
# bytes, no registers, no smem. Applied on top of a build that already has the UNR bits (mk_unr.py: MX bits 0-2).
#   python3 scratch/runs32/mk_tpl2.py <src.py> <dst.py> <module> "layer:m:(cand):mode" [...]
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 3) << 1) | (((c >> 61) & 3) << 3)); }   // MX & 1: MX, & 2: UN4, & 4: UNF, & 8: ACC2, & 16: EF',
     '__host__ __device__ constexpr int code_mx(long long c) { return (int)(((c >> 58) & 1) | (((c >> 59) & 3) << 1) | (((c >> 61) & 3) << 3) | (((c >> 44) & 3) << 5)); }   // MX & 1: MX, & 2: UN4, & 4: UNF, & 8: ACC2, & 16: EF, >> 5: TPL')
sub1('''  auto step = [&](const int s, const int n, const bool full = false, const bool noload = false) {
    uint32_t b[MT][8];''', '''  auto step = [&](const int s, const int n, const bool full = false, const bool noload = false) {
    uint32_t b[MT][8];
    if constexpr (TPLN > 0) {   // TPL: L2 prefetch of this warp's last TPLN units, two steps before the first of them
      if (n == KUC - TPLN - 2 && !mw) {   // every lane: its own 16 B of each 512 B third of the unit (wl has lane * 16)
#pragma unroll
        for (int j = 0; j < TPLN; j++)
#pragma unroll
          for (int r = 0; r < RT; r++)
#pragma unroll
            for (int q3 = 0; q3 < 3; q3++)
              asm volatile("prefetch.global.L2::evict_last [%0];" :: "l"(wl + (size_t)(KUC - TPLN + j) * sstride + r * UB + q3 * 512) : "memory");
      }
    }''')
# TPLN derived from MX next to the UNR flags
sub1('''  constexpr bool UNF = (MX & 4) && KUC > 0;''', '''  constexpr bool UNF = (MX & 4) && KUC > 0;
  constexpr int TPLN = ((MX >> 5) & 3) == 0 ? 0 : ((MX >> 5) & 3) + 1;   // TPL modes 1 / 2 / 3 -> last 2 / 3 / 4 units
  static_assert(TPLN == 0 || (KUC >= TPLN + 3 && !F11 && !EH && !MINI && !MWX), "TPL: compile-time unit count >= TPLN + 3, 12-bit units");''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
xl = re.search(r'^#define RD_XLIST (.*)$', s, re.M)
ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
have = {tuple(int(v) for v in e) for e in ents}
newx, added = [], []
for spec in sys.argv[4:]:
    layer, m, rest = spec.split(':', 2)
    tup, mode = rest.rsplit(':', 1)
    c = ast.literal_eval(tup); mode = int(mode)
    assert c[0] == 'rd' and not (c[5] >> 44) & 3, c
    key = (layer, int(m))
    assert c in cd[key], ('base not in bucket', key, c)
    base = [e for e in have if e[:4] == tuple(c[1:5]) and e[5] == c[5]]
    assert base and base[0][4] >= mode + 1 + 3, ('KUC too small or no RDX', c, base)
    t = c[:5] + (c[5] | (mode << 44),)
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
print(SRC, '->', DST, len(s.encode()), 'bytes; TPL twins', len(added), '; RDX +', len(newx))
for k, t in added: print('  ', k, t)
