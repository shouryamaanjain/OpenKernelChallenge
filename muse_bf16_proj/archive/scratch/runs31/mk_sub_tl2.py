# Build <dst> = <src: sub_v138.py> + TL2 (rd code bit 25 -> OPT 256, the retired AB_NODEC ablation): the last unit's
# loads go out one step early. The H100 / H200 timelines show every rd kernel's CTA ends spread ~0.8-1.0 us past the median
# with ST = 1 (qkv / pooler m=1, qkv m=16) vs ~0.4-0.55 with ST = 2: once most CTAs are done the DRAM idles while the
# stragglers still walk their last units one round trip at a time. TL2 (ST = 1, CP = 0, KUC >= 3): the KUC loop stops
# after unit KUC - 3 (whose step issued unit KUC - 2's loads), unit KUC - 1's weights (+ x fragments unless XJ) go out
# right behind into a tail buffer, units KUC - 2 and KUC - 1 run without loads. Same units, same accumulation order:
# bit-exact with the base pick.
#   python3 scratch/runs31/mk_sub_tl2.py <src.py> <dst.py> <module> [--twins <json {"layer|m": [[mt, st, wk, cs, code]]}>]
import re, sys, ast, json
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
TLB = 1 << 25


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


sub1('''  constexpr bool AB_NOMMA = false, AB_NODEC = OPT & 256, AB_NOX = OPT & 512;   // probe ablations (OPT 128 = BQ)''',
     '''  constexpr bool AB_NOMMA = false, AB_NODEC = false, AB_NOX = OPT & 512;   // probe ablations (OPT 128 = BQ, OPT 256 = TL2)''')
sub1('''// code bits 25-27 (probes only): ablations OPT 256 no decode (raw words as A), 512 no x loads, 1024 no escape patching''',
     '''// code bit 25 (OPT 256, TL2; ST = 1, CP = 0, KUC >= 3): the last unit's loads go out with the one before (tail buffer), so
// a straggling warp's last two units cost one DRAM round trip, not two
// code bits 26-27 (probes only): ablations OPT 512 no x loads, 1024 no escape patching''')
sub1('''  constexpr bool VEE = VE && !SWE && (OPT & 16777216);''',
     '''  constexpr bool VEE = VE && !SWE && (OPT & 16777216);
  constexpr bool TL2 = (OPT & 256) && ST == 1 && CP == 0 && KUC >= 3 && !F11 && !EH && !MINI && !MWX && (XJ == 0 || XJ == 2);''')
# step(): optional no-load flag
sub1('''  auto step = [&](const int s, const int n, const bool full = false) {''',
     '''  auto step = [&](const int s, const int n, const bool full = false, const bool noload = false) {''')
cnt = src.count('''      if (full || n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }''')
assert cnt == 2, cnt
src = src.replace('''      if (full || n + ST < nu) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }''',
                  '''      if (!noload && (full || n + ST < nu)) { if constexpr (LEAN) load_n(s); else load(s, n + ST); }''')
# the TL2 loop path ahead of PEEL
sub1('''    static_assert(KUC % ST == 0, "KUC: whole ST groups");
    if constexpr (PEEL) {''', '''    static_assert(KUC % ST == 0, "KUC: whole ST groups");
    if constexpr (TL2) {
      if (!mw) {
        uint4 tw_[RT][3], tx_[XJ ? 1 : MT][2];
#pragma unroll 2
        for (int n0 = 0; n0 < KUC - 2; n0++) {
          step(0, n0, true);   // issues unit n0 + 1's loads
          if constexpr (VEE) { if (n0 == 0) ve_pass(); }
          if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); if constexpr (VEG) vgather(); }
        }
        // unit KUC - 2's loads are in flight in slot 0: unit KUC - 1's go out right behind them into the tail buffer
#pragma unroll
        for (int r = 0; r < RT; r++) {
          const uint8_t* p = wl + (size_t)(KUC - 1) * sstride + r * UB;
          tw_[r][0] = ldw(p); tw_[r][1] = ldw(p + 512); tw_[r][2] = ldw(p + 1024);
        }
        if constexpr (!XJ) {
#pragma unroll
          for (int i = 0; i < MT; i++) { const __nv_bfloat16* q = xl + trow[i] + (KUC - 1) * 64; tx_[i][0] = ldx(q); tx_[i][1] = ldx(q + 8); }
        }
        step(0, KUC - 2, false, true);
#pragma unroll
        for (int r = 0; r < RT; r++) { wv[0][r][0] = tw_[r][0]; wv[0][r][1] = tw_[r][1]; wv[0][r][2] = tw_[r][2]; }
        if constexpr (!XJ) {
#pragma unroll
          for (int i = 0; i < MT; i++) { xv[0][i][0] = tx_[i][0]; xv[0][i][1] = tx_[i][1]; }
        }
        step(0, KUC - 1, false, true);
      }
    } else if constexpr (PEEL) {''')

if '--twins' in sys.argv:
    picks = json.loads(open(sys.argv[sys.argv.index('--twins') + 1]).read())
    xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
    ents = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', xl.group(1))
    allrdx = re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', src)
    have = {tuple(int(v) for v in e) for e in allrdx}
    by5 = {(e[0], e[1], e[2], e[3], e[5]): e for e in have}
    k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
    cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
    add, nt = [], 0
    for key, lst in picks.items():
        layer, mb = key.split('|')[0], int(key.split('|')[1])
        for mt, st_, wk, cs, code in lst:
            base = by5.get((mt, st_, wk, cs, code))
            assert base, ('no RDX for', key, mt, st_, wk, cs, code)
            tw = base[:5] + (code | TLB,)
            if tw not in have and tw not in add:
                add.append(tw)
            ch = ('rd', mt, st_, wk, cs, code | TLB)
            if ch not in cd[(layer, mb)]:
                cd[(layer, mb)] = list(cd[(layer, mb)]) + [ch]; nt += 1
    src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'RDX({t[0]}, {t[1]}, {t[2]}, {t[3]}, {t[4]}, {t[5]})' for t in add), 1)
    k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
    lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
    src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
    print('TL2 twins', nt, 'RDX +', len(add))
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes')
