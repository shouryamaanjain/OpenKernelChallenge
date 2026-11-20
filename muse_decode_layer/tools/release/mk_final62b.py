"""final62b builder from sub_f62ps.py (= final62a + MoE session's MOENEW port + moe8 PACKSC + the b 8-only MOENEW bit):
MOENEW only at bucket 8 (_MOEX bit 256; the MPL2 block, dead without MPASS, removed), moe8 PACKSC default on, the dead
UZK 8 + UZP instance removed (UZK 4 production), comments trimmed. usage: python3 dev/mk_final62b.py OUT MOEX=.. M8PS=.."""
import sys
out = sys.argv[1]
kv = dict(a.split("=", 1) for a in sys.argv[2:])
s = open("sub_f62ps.py").read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""#if defined(MOENEW) && defined(MPASS)
// MOENEW / MPL2 (muse_moe_w4a16): an expert with several column passes keeps its units in L2 for the other pass
tma_load_ef(dst, base, STAGE, full, S.nche[d.e] > 1 ? l2_evict_normal() : pol);
#else
tma_load_ef(dst, base, STAGE, full, pol);
#endif""", """tma_load_ef(dst, base, STAGE, full, pol);""")
rep("""    if ((x & 128) or ((x & 256) and b == 8)) and "-DDBG_NOW" in f:
        f = f + ["-DMOENEW"]  # muse_moe_w4a16 PACKSC + MPL2 port (bitwise identical); off by default""",
    """    if (x & 256) and b == 8 and "-DDBG_NOW" in f:
        f = f + ["-DMOENEW"]  # muse_moe_w4a16 PACKSC port (bitwise identical)""")
i = s.index("if (zk > 4 && zpar) wgemm_launch<8, 8, true, 8, true>(")
j = s.index("\n", i)
s = s[:i] + s[j + 1:]
assert s[i:].startswith("else if (zk > 4) wgemm_launch<8, 8, true, 8>("), s[i:i + 80]
s = s[:i] + s[i + len("else "):]   # the remaining chain now starts with a plain if
rep("""// MOENEW / PACKSC (muse_moe_w4a16): rows g / g+8's scales as one bf16x2; HMUL2 broadcasts a half (bitwise = scale2 x2)
""", "")
for k, pre in (("MOEX", '_MOEX = int(os.environ.get("MUSE_MOEX", "'), ("M8PS", '_M8PS = int(os.environ.get("MUSE_M8PS", "'),
               ("UZP", '_UZP = int(os.environ.get("MUSE_UZP", "')):
    if k in kv:
        i = s.index(pre) + len(pre); j = s.index('"', i)
        s = s[:i] + kv[k] + s[j:]
s = s.replace('load_inline("muse_layer_v384z62", cpp_sources=CPP_SRC', 'load_inline("muse_layer_v384z62b", cpp_sources=CPP_SRC')
compile(s, out, "exec")
open(out, "w").write(s)
n = len(s.encode())
print(out, n, "bytes", kv, "OVER 1 MB" if n >= 1_000_000 else "ok")
