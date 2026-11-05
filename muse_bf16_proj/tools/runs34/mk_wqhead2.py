# wq "GW + small head" W ring (Nov 4 candidate, gated on the H200 [diag] rps copy-size columns): chunked W (GW = 2^GS
# k-blocks per bulk copy / ring slot, big-copy stream) whose FIRST chunk is issued as GW per-k-block copies, each on its own
# head barrier, so every K phase starts on its own 6 KB piece instead of waiting for the whole 24 KB chunk (chunked GS
# lost on the H200 by waiting ~1 us for the first big chunk). HEAD = wq ABL bit 18 (262144), candidate field 14 -> abl_dp
# bit 37. Slot 0's full barrier completes its phase 0 with a plain arrive (no data), so refills / parities are unchanged.
#   python3 scratch/runs33/mk_wqhead.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
w0 = s.index("\nnamespace wq {"); w1 = s.index("}  // namespace wq\n", w0)
ns = s[w0:w1]
def subn(old, new, where='ns'):
    global ns, s
    if where == 'ns':
        assert ns.count(old) == 1, ('ns', ns.count(old), old[:90]); ns = ns.replace(old, new)
    else:
        assert s.count(old) == 1, ('s', s.count(old), old[:90]); s = s.replace(old, new)
# Geo: room for 8 head barriers
subn("static constexpr int SMEM = 1024 + OFF_BAR + (2 * XS + 2 * WS + 2) * 8 + 16;",
     "static constexpr int SMEM = 1024 + OFF_BAR + (2 * XS + 2 * WS + 2 + 8) * 8 + 16;   // + 8 HEAD barriers (mk_wqhead)")
subn("  uint64_t* recbar = rbar + 1;          // the escape records (their own barrier: every K phase waits for them)\n",
     "  uint64_t* recbar = rbar + 1;          // the escape records (their own barrier: every K phase waits for them)\n"
     "  uint64_t* whead = recbar + 1;         // HEAD (ABL 262144): chunk 0's GW per-k-block barriers (scratch/runs33/mk_wqhead.py)\n")
subn("  constexpr int abl = ABL;\n",
     "  constexpr int abl = ABL;\n  constexpr bool HEAD = (ABL & 262144) && GW > 1;\n  static_assert(!HEAD || (GW <= 8 && WC == 0), \"HEAD: chunked TMA W ring\");\n")
# producer: head barrier init, chunk 0 as GW per-k-block copies
subn("    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW * GW); }\n",
     "    for (int i = 0; i < WS; i++) { mbar_init(s2u(&wfull[i]), 1); mbar_init(s2u(&wempty[i]), NCW * GW); }\n"
     "    if constexpr (HEAD) for (int i = 0; i < GW; i++) mbar_init(s2u(&whead[i]), 1);\n")
subn("""  auto wload = [&](const int j) {
    const int slot = j % WS;   // j: W chunk (GW k-blocks)
""", """  auto wload = [&](const int j) {
    const int slot = j % WS;   // j: W chunk (GW k-blocks)
    if constexpr (HEAD) {
      if (j == 0 && !p.ri && !(abl & 8)) {   // chunk 0 = GW per-k-block copies ([GW][WB] contiguous in the chunked layout)
        for (int i = 0; i < GW; i++) {
          mbar_expect_tx(s2u(&whead[i]), GG::WB);
          bulk_g2s_ef(wring + i * GG::WB, wsrc + (size_t)i * GG::WB, GG::WB, s2u(&whead[i]), pol);
        }
        mbar_arrive(s2u(&wfull[0]));   // slot 0's phase 0 completes without data: chunk 0's readers wait on whead
        return;
      }
    }
""")
# consumer: k-blocks of chunk 0 wait on their head barrier
subn("    else if (!(abl & (16 | 4096)) && !((abl & 32768) && (j & 1))) mbar_wait(s2u(&wfull[slot]), ((j / GW) / WS) & 1);\n",
     "    else if (!(abl & (16 | 4096)) && !((abl & 32768) && (j & 1))) {\n"
     "      if (HEAD && j < GW) mbar_wait(s2u(&whead[j]), 0);\n"
     "      else mbar_wait(s2u(&wfull[slot]), ((j / GW) / WS) & 1);\n"
     "    }\n")
s = s[:w0] + ns + s[w1:]
# host: ABL bit 18 from abl_dp bit 37; candidate field 14
subn("const int64_t abl = (abl_dp & 0xFFFF) | (((abl_dp >> 35) & 3) << 16), KQ =",
     "const int64_t abl = (abl_dp & 0xFFFF) | (((abl_dp >> 35) & 3) << 16) | (((abl_dp >> 37) & 1) << 18), KQ =", where='s')
subn("| ((ch[13] if len(ch) > 13 else 0) << 35))", "| ((ch[13] if len(ch) > 13 else 0) << 35) | ((ch[14] if len(ch) > 14 else 0) << 37))", where='s')
INST = "  WQLA(32, 1, 3, 4, 16, 262144, 2561, 4) WQLA(32, 1, 3, 3, 16, 262144, 2561, 4) WQLA(32, 1, 3, 8, 16, 262144, 1281, 4)   // qkv m=32 head twins (mk_wqhead2)\n"
mark = "#define WQL(nt, nwg, cl, ws, xs, dp, kq) WQLA(nt, nwg, cl, ws, xs, 0, dp, kq)\n  WQ_LIST(WQL)\n"
subn(mark, mark + INST, where='s')
# candidates: head twins + their no-head chunked controls (same in-flight W bytes as the picks)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
# (qkv m=32 runs CL 3: its 128 k-blocks split 42 / 43 per rank, not a multiple of GW, so no chunked layout -> unpooler only)
add = {('qkv_gate', 32): [('wq', 32, 1, 3, 4, 16, 1, 4, 1, 0, 0, 0, 2, 0, 1), ('wq', 32, 1, 3, 3, 16, 1, 4, 1, 0, 0, 0, 2, 0, 1), ('wq', 32, 1, 3, 8, 16, 1, 4, 1, 0, 0, 0, 1, 0, 1)]}
for key, cs in add.items():
    for c in cs:
        if c not in cd[key]: cd[key] = list(cd[key]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; head twins', sum(len(v) for v in add.values()))
