# exp56 = <src with rtzy TL (+ paced)> + TLE (OPT 32768): thread 0 initializes the barriers and issues the TL stages that
# need no wait (all NS, or the first P of a paced twin) BEFORE the CTA barrier; the helper TMA thread continues after it.
# Why: rtzy's copies went out only after the barrier init + __syncthreads (~550-690 clk after CTA entry, clock64
# stamps scratch/runs34/mk_rtzy_pdiag.py) while og / dg / wq issue at entry; mq EARLY (same idea) won the H100 A/B at
# o m=32. Twins: m=256 (2,8,7,2,3,1,0, 37505 / 53889), (2,8,6,2,3,1,0, 37505), m=128 (1,8,8,1,3,1,0, 37505 / 53889).
#   python3 scratch/runs34/mk_rtzye.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
a = s.index("namespace rtzy {"); b = s.index("}  // namespace rtzy", a)
body = s[a:b]
def sub1(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:90]); body = body.replace(old, new)
sub1('''  if (tid == 0) {
    for (int j = 0; j < NS; j++) { mbar_init(s2u(&full[j]), TLD ? 1 : NLD); mbar_init(s2u(&empty[j]), NCT); }
    mbar_init(s2u(rdy), 1);
    if (CL == 2) { mbar_init(s2u(rbar), 1); mbar_expect_tx(s2u(rbar), GG::RECV); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
''', '''  constexpr bool TLE = TLD && (OPT & 32768);   // mk_rtzye.py: thread 0 issues the no-wait TL stages before the CTA barrier
  constexpr int PACE_ = (OPT & 24576) ? ((OPT >> 13) & 3) + 1 : 0;
  constexpr int NE_ = TLE ? (PACE_ ? (PACE_ < NS ? PACE_ : NS) : NS) : 0;
  if (tid == 0) {
    for (int j = 0; j < NS; j++) { mbar_init(s2u(&full[j]), TLD ? 1 : NLD); mbar_init(s2u(&empty[j]), NCT); }
    mbar_init(s2u(rdy), 1);
    if (CL == 2) { mbar_init(s2u(rbar), 1); mbar_expect_tx(s2u(rbar), GG::RECV); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if constexpr (TLE) {
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&xmapT) : "memory");
      asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&wmapT) : "memory");
      for (int j = 0; j < NE_; j++) {
        const uint32_t st_ = sb + j * GG::STAGE, fb = s2u(&full[j]);
        mbar_expect_tx2(fb, GG::XT + RW * GG::WT);
        tma2d(st_, &xmapT, (kb0 + j) * 64, t0, fb);
        tma4d(st_ + GG::XT, &wmapT, 0, 0, kb0 + j, rg * RW, fb);
      }
    }
  }
''')
sub1('''        for (int j = 0; j < KBC; j++) {
          const int slot = j % NS;
          if (j >= NS) mbar_wait(s2u(&empty[slot]), ((j / NS) - 1) & 1);
          else if (PACE && j >= PACE)''', '''        for (int j = NE_; j < KBC; j++) {
          const int slot = j % NS;
          if (j >= NS) mbar_wait(s2u(&empty[slot]), ((j / NS) - 1) & 1);
          else if (PACE && j >= PACE)''')
s = s[:a] + body + s[b:]
NEW = [(2, 8, 7, 2, 3, 1, 0, 37505), (2, 8, 7, 2, 3, 1, 0, 53889), (2, 8, 6, 2, 3, 1, 0, 37505), (1, 8, 8, 1, 3, 1, 0, 37505), (1, 8, 8, 1, 3, 1, 0, 53889)]
first = s.index("#define RTZY_LIST ")
line_end = s.index("\n", first)
s = s[:line_end] + "".join(" RTZYL(%d, %d, %d, %d, %d, %d, %d, %d)" % t for t in NEW) + s[line_end:]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for t in NEW:
    k = ('router', 256 if t[0] == 2 else 128); c = ('rtzy',) + t
    if c not in cd[k]: cd[k] = list(cd[k]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
i = s.index("\nTUNE_MARGIN = "); j = s.index("\n", i + 1)
s = s[:j] + "; exp56: + rtzy TLE twins (mk_rtzye.py)" + s[j:]
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'router 128:', cd[('router', 128)], '256:', cd[('router', 256)])
