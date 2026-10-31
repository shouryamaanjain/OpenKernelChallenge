"""v298 = v297 + _WCMSU: the unpooler's wgemmc call (8 < T <= 32 when _UKUNP does not route it to muse_bf16_proj's
rd / wq) also gets the mma.sync consumer flag (prew bit 20). Probe knob: {_UKUNP: 0} puts the unpooler on wgemmc.
usage: python dev/build_v298.py   (reads sub_v297.py, writes sub_v298.py)"""
SRC, OUT = "sub_v297.py", "sub_v298.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep("_BND6 = int(", "_WCMSU = int(os.environ.get(\"MUSE_WCMSU\", \"1\"))   # v298: the unpooler's wgemmc (8 < T <= 32) on mma.sync consumers\n_BND6 = int(")
rep("""        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, st["nozi"])""",
    """        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW | ((_WCMSU if T > 8 else 0) << 20), st["nozi"])""")
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
