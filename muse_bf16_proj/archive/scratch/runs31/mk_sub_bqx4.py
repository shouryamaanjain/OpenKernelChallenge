# Build <dst> = <src: sub_v140.py> + BQX4 (rd code bit 26 -> OPT 512, the retired AB_NOX ablation, with BQ): 4 extra warps
# per CTA stream the extra-strip piece (<= 3 units each) instead of BQX = 3 (<= 4 units each). H100 cold: 3 extra warps beat
# 2 by ~0.9 us; the H200 tuner decides 3 vs 4. Twins of the VE-based BQ candidates at qkv m=1 / 8 (no SWE warp: 16 + 1 +
# 4 = 21 warps -> 80 regs, enough for MT 1).
#   python3 scratch/runs31/mk_sub_bqx4.py <src.py> <dst.py> <module>
import re, sys, ast
SRC, DST, MOD = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(SRC).read()
X4 = 1 << 26
BQB, U2L, LEAN = 1 << 24, (1 << 52) | (1 << 53), 1 << 53


def sub1(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:120])
    src = src.replace(old, new)


sub1('''  constexpr bool AB_NOMMA = false, AB_NODEC = false, AB_NOX = OPT & 512;   // probe ablations (OPT 128 = BQ, OPT 256 = TL2)''',
     '''  constexpr bool AB_NOMMA = false, AB_NODEC = false, AB_NOX = (OPT & 512) && !(OPT & 128);   // probe ablations (OPT 128 = BQ, OPT 256 = TL2, OPT 512 with BQ = BQX4)
  constexpr int BQXN = (OPT & 512) ? 4 : BQX;        // BQ extra warps (code bit 26 with BQ: 4)''')
sub1('''// code bits 26-27 (probes only): ablations OPT 512 no x loads, 1024 no escape patching''',
     '''// code bit 26 (OPT 512): with BQ, 4 extra warps instead of BQX; without BQ (probes only) no x loads; code bit 27 (probes
// only): OPT 1024 no escape patching''')
sub1('''((OPT & 128) ? 32 * (1 + BQX) : 0), OB) kern(''', '''((OPT & 128) ? 32 * (1 + ((OPT & 512) ? 4 : BQX)) : 0), OB) kern(''')
sub1('''((opt_ & 128) ? 32 * (1 + BQX) : 0), smem, st>>>''', '''((opt_ & 128) ? 32 * (1 + ((opt_ & 512) ? 4 : BQX)) : 0), smem, st>>>''')
sub1('''      constexpr int BQXU = (12 + BQX - 1) / BQX;     // units per extra warp at most (pieces <= 12 k-blocks)''',
     '''      constexpr int BQXU = (12 + BQXN - 1) / BQXN;   // units per extra warp at most (pieces <= 12 k-blocks)''')
sub1('''        const int u = bqx_j + t * BQX;
        if (u + BQX < bq_len) ldu((t + 1) & 1, u + BQX);''', '''        const int u = bqx_j + t * BQXN;
        if (u + BQXN < bq_len) ldu((t + 1) & 1, u + BQXN);''')
sub1('''      asm volatile("bar.arrive 7, %0;" :: "n"((BQX + 1) * 32) : "memory");''',
     '''      asm volatile("bar.arrive 7, %0;" :: "n"((BQXN + 1) * 32) : "memory");''')
sub1('''        asm volatile("bar.sync 7, %0;" :: "n"((BQX + 1) * 32) : "memory");''',
     '''        asm volatile("bar.sync 7, %0;" :: "n"((BQXN + 1) * 32) : "memory");''')
sub1('''          for (int q = 0; q < BQX; q++) { const float4 u = bqs[(q * MT + i) * 32 + lane];''',
     '''          for (int q = 0; q < BQXN; q++) { const float4 u = bqs[(q * MT + i) * 32 + lane];''')
# code_opt: code bit 26 -> OPT 512 already via (((c >> 24) & 15) << 7)
assert '(((c >> 24) & 15) << 7)' in src
# twins: VE-based BQ candidates at qkv m=1 / 8 (MT 1, no SWE)
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
cd = ast.literal_eval(src[k0 + len("\nCANDS = "):e0 + 2])
allrdx = {tuple(int(v) for v in e) for e in re.findall(r'RDX\((\d+), (\d+), (\d+), (\d+), (\d+), (\d+)\)', src)}
by5 = {(e[0], e[1], e[2], e[3], e[5]): e for e in allrdx}
add, nt = [], 0
for key in (('qkv_gate', 1), ('qkv_gate', 8)):
    for c in list(cd[key]):
        if c[0] == 'rd' and c[1] == 1 and (c[5] >> 24) & 1 and not (c[5] >> 37) & 1 and not c[5] & X4:
            base = by5[(c[1], c[2], c[3], c[4], c[5])]
            tw = base[:5] + (c[5] | X4,)
            if tw not in allrdx and tw not in add:
                add.append(tw)
            ch = c[:5] + (c[5] | X4,)
            if ch not in cd[key]:
                cd[key] = list(cd[key]) + [ch]; nt += 1
xl = re.search(r'^#define RD_XLIST (.*)$', src, re.M)
src = src.replace(xl.group(0), xl.group(0) + ' ' + ' '.join(f'RDX({t[0]}, {t[1]}, {t[2]}, {t[3]}, {t[4]}, {t[5]})' for t in add), 1)
k0 = src.index("\nCANDS = {"); e0 = src.index("\n}\n", k0)
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k0 + 1] + "\n".join(lines) + src[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', src)
assert len(set(mods)) == 1, mods
src = src.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(src)
print(SRC, '->', DST, len(src.encode()), 'bytes; BQX4 twins', nt, 'RDX +', len(add))
