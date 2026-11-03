# exp44: wq with GW-aligned K ranks (kb0 = GW ((kp (KB / GW)) / CL); identical to the old split at GW = 1) so the
# chunked W ring (GW k-blocks per bulk copy) also runs at CL = 3: qkv m=32 twins with 12 KB (GW 2) / 24 KB (GW 4) copies.
# Why: exp40h tested big copies only on unpooler m=32, which sits near the DRAM limit at 128 CTAs (4.2 TB/s); qkv m=32
# runs 108 CTAs at 3.5 TB/s, per-CTA bound (~33 GB/s per CTA), so it is the shape where a faster per-CTA TMA stream
# would show (RESEARCH.md Session 38). Ranks at KB 128: GW 4 -> 40 / 44 / 44, GW 2 -> 42 / 42 / 44 (+3% max vs 43).
#   python3 scratch/runs34/mk_wqgw.py <src.py> <dst.py> <module>
import ast, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100]); s = s.replace(old, new)
# kernel: GW-aligned rank ranges
sub1("  const int kb0 = (kp * p.KB) / CL, KBc = ((kp + 1) * p.KB) / CL - kb0;\n",
     "  const int kb0 = GW * ((kp * (p.KB / GW)) / CL), KBc = GW * (((kp + 1) * (p.KB / GW)) / CL) - kb0;   // GW-aligned ranks (mk_wqgw.py)\n")
# host (C++): the per-rank check follows the GW-aligned split (every rank holds whole chunks when KB % GW == 0)
sub1("  for (int r = 0; GS && r < CL; r++) TORCH_CHECK((((r + 1) * KB) / CL - (r * KB) / CL) % (1 << GS) == 0, \"wq: KBc % GW != 0\");\n",
     "  TORCH_CHECK(!GS || KB % (1 << GS) == 0, \"wq: KB % GW != 0 (GW-aligned ranks, mk_wqgw.py)\");\n")
# host: stream order and escape records with the same split
sub1('''def wq_stream(un, KB, CL):
    """wg_units [RG, KB, 4 NWG, 1536] -> stream order [KBmax, RG * CL, 4 NWG * 1536]: step j holds k-block
    kb0(rank) + j of every (row group, K rank), so the whole grid reads one contiguous span per step."""
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.reshape(RG, KB, WB)
    KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
    st_ = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
''', '''def wq_stream(un, KB, CL, GW=1):
    """wg_units [RG, KB, 4 NWG, 1536] -> stream order [KBmax, RG * CL, 4 NWG * 1536]: step j holds k-block
    kb0(rank) + j of every (row group, K rank), so the whole grid reads one contiguous span per step.
    GW: rank boundaries on multiples of GW k-blocks (the chunked ring's split; the old split at GW = 1)."""
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.reshape(RG, KB, WB)
    rb = lambda kp: GW * ((kp * (KB // GW)) // CL)
    KBm = max(rb(kp + 1) - rb(kp) for kp in range(CL))
    st_ = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = rb(kp), rb(kp + 1)
''')
sub1("def plan_wq(S, KB, NWG, CL, rows, cols, hb, KQ=1):\n", "def plan_wq(S, KB, NWG, CL, rows, cols, hb, KQ=1, GW=1):\n")
sub1("    starts = torch.tensor([(k * KB) // CL for k in range(CL + 1)], dtype=torch.int64)\n    ks = torch.searchsorted(starts, kb, right=True) - 1\n    n = kb - starts[ks]\n    lane, elem = nat_lane_elem(rows, cols)\n",
     "    starts = torch.tensor([GW * ((k * (KB // GW)) // CL) for k in range(CL + 1)], dtype=torch.int64)\n    ks = torch.searchsorted(starts, kb, right=True) - 1\n    n = kb - starts[ks]\n    lane, elem = nat_lane_elem(rows, cols)\n")
old_chunk = '''                          if _gw > 1 and f"{name}_wqu{ch[2]}_so{ch[3]}_g{ch[12]}" not in st:
                              # chunked stream order [KBm / GW][G][GW][WB]: a CTA's GW consecutive k-blocks contiguous
                              so_ = st[f"{name}_wqu{ch[2]}_so{ch[3]}"]
                              assert all((((r_k + 1) * KB) // ch[3] - (r_k * KB) // ch[3]) % _gw == 0 for r_k in range(ch[3])), "wq chunked W: KBc % GW"
'''
new_chunk = '''                          if _gw > 1 and f"{name}_wqu{ch[2]}_so{ch[3]}_g{ch[12]}" not in st:
                              # chunked stream order [KBm / GW][G][GW][WB]: a CTA's GW consecutive k-blocks contiguous;
                              # GW-aligned rank split (mk_wqgw.py; the plain SO stream at CL = 1)
                              so_ = wq_stream(st[f"{name}_wqu{ch[2]}"], KB, ch[3], _gw) if ch[3] > 1 else st[f"{name}_wqu{ch[2]}_so{ch[3]}"]
                              assert so_.shape[0] % _gw == 0 and all((_gw * (((r_k + 1) * (KB // _gw)) // ch[3]) - _gw * ((r_k * (KB // _gw)) // ch[3])) % _gw == 0 for r_k in range(ch[3])), "wq chunked W: KBc % GW"
'''
sub1(old_chunk, new_chunk)
sub1("                              st[\"plans\"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7]).to(dev)\n",
     "                              st[\"plans\"][key] = plan_wq(S, KB, ch[2], ch[3], r_, c_, h_, ch[7], _gw).to(dev)\n")
# instantiations + qkv m=32 chunked twins
INST = "  WQLA(32, 1, 3, 4, 16, 0, 2561, 4) WQLA(32, 1, 3, 3, 16, 0, 2561, 4) WQLA(32, 1, 3, 8, 16, 0, 1281, 4)   // qkv m=32 chunked (mk_wqgw.py)\n"
mark = "#define WQL(nt, nwg, cl, ws, xs, dp, kq) WQLA(nt, nwg, cl, ws, xs, 0, dp, kq)\n  WQ_LIST(WQL)\n"
sub1(mark, mark + INST)
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
add = [('wq', 32, 1, 3, 4, 16, 1, 4, 1, 0, 0, 0, 2), ('wq', 32, 1, 3, 3, 16, 1, 4, 1, 0, 0, 0, 2), ('wq', 32, 1, 3, 8, 16, 1, 4, 1, 0, 0, 0, 1)]
for c in add:
    if c not in cd[('qkv_gate', 32)]: cd[('qkv_gate', 32)] = list(cd[('qkv_gate', 32)]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes; qkv m=32 chunked twins', len(add))
