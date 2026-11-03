# wqx stagger (ABL 128 -> 250 ns, 512 -> 500 ns; free bits): the W producer issues ring chunk 0 in the prologue and
# the rest of the initial ring SG ns after the CTA sync (STAG waited for chunk 0 to LAND, which idled the stream:
# probe_st1 22.4 vs 21.6). H200 probe_tl1 (unpooler m=128 wqx (4,3,2)): W chunk 0 lands at 2.30 us vs x chunk 0 at
# 1.02 because every CTA's chunks 1-2 share the DRAM queues with it; the loop is consumer-bound (0.74 us per chunk vs
# 0.68 us arrivals), so an earlier first chunk moves the loop end. Exact by construction (same copies, same bytes).
# Adds twins ('wqx', WS, XS, S, ABL | 128) and (.., ABL | 512) of every wqx candidate in unpooler m=128.
#   python3 scratch/runs33/mk_wqxstag.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s_all = open(SRC).read()
a0 = s_all.index("\nnamespace wqx {"); a1 = s_all.index("}  // namespace wqx\n", a0)
s = s_all[a0:a1]   # patch only the wqx namespace (wqxp carries a copy of the same producer code)
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('''  constexpr bool STAG = ABL & 8388608;   // exact option: staggered W start (chunk 0 first, rest of the ring after it lands)''',
     '''  constexpr bool STAG = ABL & 8388608;   // exact option: staggered W start (chunk 0 first, rest of the ring after it lands)
  constexpr int SGNS = (ABL & 128) ? 250 : (ABL & 512) ? 500 : 0;   // exact option: chunk 0 first, the rest SGNS ns later''')
sub1('''    if (!NOW) for (int c = 0; c < (STAG ? 1 : WS) && c < NCH; c++) wload(c);''',
     '''    if (!NOW) for (int c = 0; c < ((STAG || SGNS > 0) ? 1 : WS) && c < NCH; c++) wload(c);''')
sub1('''        if constexpr (STAG) {   // the rest of the initial W ring only after chunk 0 landed (first chunks arrive sooner)
          mbar_wait(s2u(&wfull[0]), 0);
          for (int c = 1; c < WS && c < NCH; c++) wload(c);
        }''', '''        if constexpr (STAG) {   // the rest of the initial W ring only after chunk 0 landed (first chunks arrive sooner)
          mbar_wait(s2u(&wfull[0]), 0);
          for (int c = 1; c < WS && c < NCH; c++) wload(c);
        }
        if constexpr (SGNS > 0) {   // stagger: the rest of the initial ring SGNS ns after chunk 0 (no wait on its landing)
          __nanosleep(SGNS);
          for (int c = 1; c < WS && c < NCH; c++) wload(c);
        }''')
s = s_all[:a0] + s + s_all[a1:]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
key = ('unpooler', 128)
new = []
for c in cd[key]:
    if c[0] == 'wqx' and not (c[4] & (128 | 512)):
        for b in (128, 512):
            t = c[:4] + (c[4] | b,) + c[5:]
            if t not in cd[key]: new.append(t)
cd[key] = list(cd[key]) + new
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
# instantiations: the WQX_LIST define at the top of CUDA_SRC
m = re.search(r'#define WQX_LIST\(X\) (X\([^\n]*)\n', s)
assert m, 'WQX_LIST'
lst = m.group(1)
add = ' '.join(f"X({t[1]}, {t[2]}, {t[3]}, {t[4]})" for t in new)
s = s.replace(m.group(0), f'#define WQX_LIST(X) {lst} {add}\n', 1)
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; added', new)
