# exp54 = <src with rtzy TL> + paced TL issue (OPT bits 8192 / 16384): the TL helper issues stage j (j < NS) only once
# stage j - P has landed (P = 2 / 3 / 4 for OPT & 24576 = 8192 / 16384 / 24576) instead of the whole ring at t = 0.
# Why: router m=256 rtzy requests 7 stages x 32 KB per CTA at once (10.5 MB of unique DRAM bytes), so its first k-block
# lands at 2.05 us (probe_tl128) while its loop is smem-bound (0.4 us per k-block > the DRAM rate): ~2 stages per CTA in
# flight already saturate DRAM, and fewer requests in front of stage 0 land it ~0.6 us earlier. Math unchanged (exact).
#   python3 scratch/runs34/mk_rtzyp.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
a = s.index("namespace rtzy {"); b = s.index("}  // namespace rtzy", a)
body = s[a:b]
old = '''        for (int j = 0; j < KBC; j++) {
          const int slot = j % NS;
          if (j >= NS) mbar_wait(s2u(&empty[slot]), ((j / NS) - 1) & 1);
          const uint32_t st_ = sb + slot * GG::STAGE, fb = s2u(&full[slot]);'''
assert body.count(old) == 1
body = body.replace(old, '''        constexpr int PACE = (OPT & 24576) ? ((OPT >> 13) & 3) + 1 : 0;   // paced TL issue (mk_rtzyp.py)
        for (int j = 0; j < KBC; j++) {
          const int slot = j % NS;
          if (j >= NS) mbar_wait(s2u(&empty[slot]), ((j / NS) - 1) & 1);
          else if (PACE && j >= PACE) mbar_wait(s2u(&full[j - PACE]), 0);   // stage j - PACE (first phase) has landed
          const uint32_t st_ = sb + slot * GG::STAGE, fb = s2u(&full[slot]);''')
s = s[:a] + body + s[b:]
NEW = [(2, 8, 7, 2, 3, 1, 0, 4737 + 8192), (2, 8, 7, 2, 3, 1, 0, 4737 + 16384), (2, 8, 7, 2, 3, 1, 0, 4737 + 24576),
       (1, 8, 8, 1, 3, 1, 0, 4737 + 16384), (1, 8, 8, 1, 3, 1, 0, 4737 + 24576)]
first = s.index("#define RTZY_LIST ")
line_end = s.index("\n", first)
s = s[:line_end] + "".join(" RTZYL(%d, %d, %d, %d, %d, %d, %d, %d)" % t for t in NEW) + s[line_end:]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for t in NEW:
    k = ('router', 256 if t[0] == 2 else 128)
    c = ('rtzy',) + t
    if c not in cd[k]: cd[k] = list(cd[k]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
i = s.index("\nTUNE_MARGIN = "); j = s.index("\n", i + 1)
s = s[:j] + "; exp54: + paced rtzy TL twins (mk_rtzyp.py)" + s[j:]
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'router 128:', cd[('router', 128)], '256:', cd[('router', 256)])
