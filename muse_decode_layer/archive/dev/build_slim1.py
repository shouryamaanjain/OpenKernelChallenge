"""slim1: drop the dead OWARM o-proj path (wgemmw host entry, its CPP declaration and binding, the _OWARM branch in
kernel_fn; _OWARM is a hard 0 since Nov 1) to make room under the 1 MB limit.  usage: python dev/build_slim1.py in.py out.py"""
import re, sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


assert re.search(r"^_OWARM = 0$", s, re.M), "_OWARM must be a hard 0"
i = s.index("void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\nint64_t prew, torch::Tensor wm,")
j = s.index("constexpr int CT_DATA", i)
body = s[i:j]
assert body.count("void wgemmw(") == 1 and "wgemm_launch<" in body
s = s[:i] + s[j:]
k = s.index("void wgemmw(torch::Tensor wpk")
e = s.index(";\n", k) + 2
assert "wm_n" in s[k:e] and s[k:e].count("\n") <= 3, s[k:e]
s = s[:k] + s[e:]
rep('"wgemmw", ', '')
m = re.search(r"        if _OWARM and window and T <= _OWARM_MAXT:\n            ext\.wgemmw\([^\n]*\n[^\n]*\n        elif _OPC and T <= 8:\n", s)
assert m, "owarm branch"
s = s[:m.start()] + "        if _OPC and T <= 8:\n" + s[m.end():]
assert "wgemmw" not in s, [l for l in s.split("\n") if "wgemmw" in l][:3]
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
