# exprot = <src> + mq ROT (ABL 524288): CTA blk starts its slot sequence at a rotated k-block group, so concurrent
# CTAs read different x / W lines (hypothesis: lockstep CTAs hot-spot the shared x lines in L2; mq EARLY, which
# tightened the start sync, cost pooler m=32 +2.1 us on the H200). The host re-keys the escape records to the rotated
# iteration (exact).
#   python3 scratch/runs34/mk_mqrot.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
a = s.index("namespace mq {"); b = s.index("}  // namespace mq", a)
body = s[a:b]
def sub1(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:90]); body = body.replace(old, new)
# rotation amount, evenly spread over the grid's row blocks
sub1("  const int nsl = (kb_end - kb_begin) / Q, sg0 = kb_begin / Q;\n",
     "  const int nsl = (kb_end - kb_begin) / Q, sg0 = kb_begin / Q;\n"
     "  const int rot_ = (ABL & 524288) ? (int)(((((long long)blk * nsl) / (int)(gridDim.x / S)) / CF::NG) * CF::NG) % nsl : 0;   // ROT (mk_mqrot.py): multiple of NG\n")
sub1("    const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + s;\n    if (u >= CF::NSG) mbar_wait(bar_empty + slot * 8, ((u / CF::NSG) - 1) & 1);\n    const uint32_t dst = sb + slot * CF::SLOT;\n    if (BYTES_)",
     "    const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + (s + rot_ < nsl ? s + rot_ : s + rot_ - nsl);\n    if (u >= CF::NSG) mbar_wait(bar_empty + slot * 8, ((u / CF::NSG) - 1) & 1);\n    const uint32_t dst = sb + slot * CF::SLOT;\n    if (BYTES_)")
sub1("        const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + s;\n        if (u >= CF::NSG) mbar_wait(bar_empty + slot * 8, ((u / CF::NSG) - 1) & 1);\n        const uint32_t dst = sb + slot * CF::SLOT;\n        if (BYTES)",
     "        const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + (s + rot_ < nsl ? s + rot_ : s + rot_ - nsl);\n        if (u >= CF::NSG) mbar_wait(bar_empty + slot * 8, ((u / CF::NSG) - 1) & 1);\n        const uint32_t dst = sb + slot * CF::SLOT;\n        if (BYTES)")
s = s[:a] + body + s[b:]
# host: escape records keyed by the ROTATED iteration (warp ph unchanged because rot is a multiple of NG = P / Q)
def subs(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90]); s = s.replace(old, new)
subs("def mq_records8(N, K, base, rows, cols, hb, NRG, P, S=1, Q=1, MAXR=32):",
     "def mq_records8(N, K, base, rows, cols, hb, NRG, P, S=1, Q=1, MAXR=32, ROT=False):")
subs("    ph, it = kbl % P, kbl // P\n    rin = rows % R\n",
     "    ph, it = kbl % P, kbl // P\n"
     "    if ROT:   # mk_mqrot.py: kernel rot_ = ((blk * nsl) // G // NG * NG) % nsl; slot s holds k-block group (s + rot_) % nsl\n"
     "        assert S == 1 and P % Q == 0\n"
     "        NG_, nsl_ = P // Q, NSQ\n"
     "        blk_ = rows // R\n"
     "        rot_ = ((blk_ * nsl_) // G // NG_ * NG_) % nsl_\n"
     "        it = ((((kbl // Q) - rot_) % nsl_) - ph // Q) // NG_\n"
     "    rin = rows % R\n")
subs('                          ekey_ = f"{name}_mqr_{ch[2]}_{ch[3]}_{s_}_{ch[4]}"',
     '                          rot_ = bool(ch[7] & 524288)   # mk_mqrot.py\n'
     '                          ekey_ = f"{name}_mqr_{ch[2]}_{ch[3]}_{s_}_{ch[4]}" + ("_rot" if rot_ else "")')
subs('                              el_ = mq_records8(S * 16, KB * 64, st[name + "_base"], r_, c_, h_, ch[2], ch[3], s_, ch[4])',
     '                              el_ = mq_records8(S * 16, KB * 64, st[name + "_base"], r_, c_, h_, ch[2], ch[3], s_, ch[4], ROT=rot_)')
first = s.index("#define MQ_LIST(X) ")
line_end = s.index("\n", first)
TW = [(('pooler', 32), "X(4, 1, 8, 2, 8, 1, 524544, 1)", ('mq', 4, 1, 8, 2, 8, 1, 524544)),
      (('o', 32), "X(4, 1, 4, 2, 4, 1, 655616, 1)", ('mq', 4, 1, 4, 2, 4, 1, 655616))]
s = s[:line_end] + "".join(" " + t[1] for t in TW) + s[line_end:]
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for k, _, c in TW:
    if c not in cd[k]: cd[k] = list(cd[k]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'pooler m=32:', cd[('pooler', 32)], 'o m=32:', cd[('o', 32)])
