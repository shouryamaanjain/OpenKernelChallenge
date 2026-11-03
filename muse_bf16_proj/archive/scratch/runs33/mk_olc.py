# Inject olc (scratch/runs33/olc.cu: compressed one-shot o GEMM, ol structure on 12-bit wq units) into a built
# submission and add ('olc', 32) / ('olc', 16) to the o m=32 / m=16 buckets.
#   python3 scratch/runs33/mk_olc.py <src.py> <dst.py> <module>
import ast, os, re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
cu = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "olc.cu")).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:90])
    s = s.replace(old, new)
sub1('''  OLL(32, 16) OLL(16, 16)
  TORCH_CHECK(false, "ol: no instantiation NT=", NT, " K=", K);
}
''', '''  OLL(32, 16) OLL(16, 16)
  TORCH_CHECK(false, "ol: no instantiation NT=", NT, " K=", K);
}
''' + cu)
sub1('''void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);
''', '''void ol_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t NT);
void olc_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT);
''')
sub1('''"wq_maxclusters", "ol_run",''', '''"wq_maxclusters", "ol_run", "olc_run",''')
sub1('''    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
''', '''    if ch[0] == "ol":
        ext.ol_run(st[layer], x, out, ch[1])
        return
    if ch[0] == "olc":   # ("olc", NT): compressed one-shot o GEMM (scratch/runs33/olc.cu)
        wst_, rec_ = st["plans"][(layer, ch)]
        ext.olc_run(wst_, x, out, rec_, st[layer + "_KB"], st[layer + "_base"], ch[1])
        return
''')
sub1('''                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "og":''', '''                  key = (name + ("_s" if sliced else ""), ch)
                  if ch[0] == "olc":   # wq units (NWG 1, CL 1, stream order) + plan_wq records (KQ 1)
                      assert not sliced and S % 4 == 0 and KB == 16
                      if key not in st["plans"]:
                          if name + "_nunits" not in st:
                              cn = compress_nat(w)
                              assert cn["base"] == comp["base"]
                              st[name + "_nunits"] = cn["units"]
                          if f"{name}_wqu1" not in st:
                              st[f"{name}_wqu1"] = wg_units(st[name + "_nunits"], 1)
                          if f"{name}_wqu1_so1" not in st:
                              st[f"{name}_wqu1_so1"] = wq_stream(st[f"{name}_wqu1"], KB, 1)
                          try:
                              st["plans"][key] = (st[f"{name}_wqu1_so1"], plan_wq(S, KB, 1, 1, r_, c_, h_, 1).to(dev).contiguous())
                          except AssertionError as e:   # too many escapes for a warp: the tuner skips it
                              print(f"[tune] {name} {ch} skipped: {e}", flush=True)
                      continue
                  if ch[0] == "og":''')
k0 = s.index("\nCANDS = {"); e0 = s.index("\n}\n", k0)
cd = ast.literal_eval(s[k0 + len("\nCANDS = "):e0 + 2])
for key, c in ((('o', 32), ('olc', 32)), (('o', 16), ('olc', 16))):
    if c not in cd[key]: cd[key] = list(cd[key]) + [c]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k0 + 1] + "\n".join(lines) + s[e0 + 2:]
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes')
