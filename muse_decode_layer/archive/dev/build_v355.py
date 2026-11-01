"""v355 = v353 + _K2O_MINT (default 1): the sk2 o-proj also for T <= 8 (o8h config; bnd4 reads its bf16 rows). Local H100
kprof: d1 s -0.7 / f -1.0 us, v1 s -3.0 / f -3.1 us (o-proj -1.5..-1.9 us after the attention; the pooler follows earlier).
usage: python dev/build_v355.py sub_v353.py sub_v355.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, """        elif _K2O and 8 < T <= 32 and st.get("k2"):   # v351: sk2 o-proj (bf16 out; bnd4 reads bf16)""",
        """        elif _K2O and _K2O_MINT <= T <= 32 and st.get("k2"):   # v351: sk2 o-proj (bf16 out; bnd4 reads bf16); v355: T >= _K2O_MINT""")
s = rep(s, """_K2O = int(os.environ.get("MUSE_K2O", "1"))""", """_K2O = int(os.environ.get("MUSE_K2O", "1"))
_K2O_MINT = int(os.environ.get("MUSE_K2O_MINT", "1"))   # v355: sk2 o-proj from this many tokens (9: only above 8)""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
