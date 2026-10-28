"""v223 = v222 + the GEMV kernel's (wgemm: o-proj / unpooler at T <= 32) L2-warming block compiled out (_OWARM 0: the
o-proj never warms the pooler's tiles; the block sat between the weight prologue and the PDL wait). The host checks
wm_n == 0. usage: python build_v223.py sub_v222.py sub_v223.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
i, j = m.end(), s.index('"""', m.end())
c = s[i:j]
old = "    if (wm_n > 0) {   // the next GEMV's (pooler) first tiles into L2 while the attention runs: pooler CTA pc's units\n"
assert c.count(old) == 1
k0 = c.index(old)
k1 = c.index("    PDL_WAIT();\n", k0)
c = c[:k0] + "#ifdef GEMV_WARM\n" + c[k0:k1] + "#endif\n" + c[k1:]
old = "    const unsigned char* wmb = wm_n > 0 ? (const unsigned char*)wm.data_ptr() : nullptr;\n"
assert c.count(old) == 1
c = c.replace(old, old + "#ifndef GEMV_WARM\n    TORCH_CHECK(wm_n == 0, \"wgemm: L2 warming is compiled out (GEMV_WARM)\");\n#endif\n")
s = s[:i] + c + s[j:]
s = re.sub(r'"muse_layer_v222', '"muse_layer_v223', s)

# WMIX phase-1 early W2 first at 32 < T <= 128 (v16): H200 ab59 -2.0 / -0.7%, ab60 -1.5 / -1.2% (v32 loses: off there)
for old, new in (("_MOEWMIX = 0 ", "_MOEWMIX = 2 "), ("_MOEWMIXT = 256 ", "_MOEWMIXT = 128 ")):
    assert s.count(old) == 1
    s = s.replace(old, new)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
