# Inject ogq (scratch/runs33/ogq.cu: og with a resident W slice and NQ token passes whose stores overlap the next pass)
# into a built submission; candidates ('ogq', NT, NQ, XS) in o m=256 / m=128.
#   python3 scratch/runs33/mk_ogq.py <src.py> <dst.py> <module>
import ast, os, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
cu = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ogq.cu")).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('''  OG_LIST
  TORCH_CHECK(false, "og: no instantiation NT=", NT, " NWG=", NWG, " KQ=", KQ, " STG=", STG, " WP=", WP);
}
''', '''  OG_LIST
  TORCH_CHECK(false, "og: no instantiation NT=", NT, " NWG=", NWG, " KQ=", KQ, " STG=", STG, " WP=", WP);
}
''' + cu)
sub1('''void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);
''', '''void og_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NWG, int64_t KQ, int64_t STG, int64_t WP, torch::Tensor dbg, int64_t abl, int64_t MW, int64_t CL);
void ogq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT, int64_t NQ, int64_t XS);
''')
sub1('''"rtc2_run", "og_run",''', '''"rtc2_run", "og_run", "ogq_run",''')
sub1('''    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
''', '''    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
    if ch[0] == "ogq":   # ("ogq", NT, NQ, XS): og with resident W and NQ overlapped token passes (scratch/runs33/ogq.cu)
        ext.ogq_run(st[layer + "_ogpk"], x, out, ch[1], ch[2], ch[3])
        return
''')
sub1('''                  if ch[0] == "og":
                      if ch[5] and name + "_ogpk" not in st:''', '''                  if ch[0] == "ogq":
                      if name + "_ogpk" not in st:
                          st[name + "_ogpk"] = pack_w_og(w)
                      continue
                  if ch[0] == "og":
                      if ch[5] and name + "_ogpk" not in st:''')
k0 = s.index("\\nCANDS = {".replace("\\\\", "\\")) if False else s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for key, cs in ((('o', 256), [('ogq', 256, 4, 8), ('ogq', 256, 2, 4)]), (('o', 128), [('ogq', 128, 2, 8), ('ogq', 128, 4, 8)])):
    for c in cs:
        if c not in cd[key]: cd[key] = list(cd[key]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes')
