"""v227 = v226's recipe on the moe session's v139 (dev/rebase_moe2.py v134c -> v139 on sub_v219c = sub_v219d, names
normalized, chain build_v220..v223, then build_v225.py with moe8 at T = 1) + the moe build recipe as a knob _MOEV:
  1 = v226 (b8 DBG_NOW, b16 WMAX_NV=16, b32 WMAX_NV=32, full)
  2 = v139's (b8 DBG_NOW, b16 DBG_NOW+MPASS (A units only, experts > 8 tokens in passes), b32 WMAX_NV=32+WCE, full+WCE)
  3 = MPASS only, 4 = WCE only, 5 = 2 with b32 DBG_NOW+MPASS too, 6 = v140 (b32 DBG_NOW+MPASS+A16R),
  7 = 6 with A16R at b16 too (A16R needs the moe v140 source). Default: argv[3] (1).
usage: python build_v227.py d223.py sub_v227.py [MOEV]"""
import re, subprocess, sys

SRC, OUT = sys.argv[1:3]
MOEV = int(sys.argv[3]) if len(sys.argv) > 3 else 1
tmp = OUT + ".tmp"
subprocess.run([sys.executable, "/home/ubuntu/okc-work/muse_decode_layer/dev/build_v225.py", SRC, tmp, "1", "1", "v227"], check=True)
s = open(tmp).read()
import os
os.remove(tmp)


def rep(old, new):
    global s
    assert s.count(old) == 1, (old[:90], s.count(old))
    s = s.replace(old, new)


rep('(["-DDBG_NOW"] if b == 8 else [f"-DWMAX_NV={b}"] if b else [])', '_moe_flags(b, v)')
rep('("" if v else "_v0")', '("" if v == 1 else f"_v{v}")')
rep("def _moe_mod(b=0, v=None):\n", '''def _moe_flags(b, v):
    """moe build flags of bucket b under recipe v (_MOEV): see build_v227.py"""
    if b == 8:
        return ["-DDBG_NOW"]
    if b == 16:
        return ["-DDBG_NOW", "-DMPASS", "-DA16R"] if v == 7 else ["-DDBG_NOW", "-DMPASS"] if v in (2, 3, 5, 6) else ["-DWMAX_NV=16"]
    if b == 32:
        return (["-DDBG_NOW", "-DMPASS", "-DA16R"] if v in (6, 7) else ["-DDBG_NOW", "-DMPASS"] if v == 5
                else ["-DWMAX_NV=32"] + (["-DWCE"] if v in (2, 4) else []))
    return ["-DWCE"] if v in (2, 4, 5, 6, 7) else []


def _moe_mod(b=0, v=None):
''')
rep("_MOEV = 1   # T >= 16 moe builds: 1 compact (CMPCT, no warming / hybrid paths), 0 the v221 builds",
    f"_MOEV = {MOEV}   # moe build recipe: 1 v226 (b16 WMAX_NV=16, no WCE), 2 v139 (b16 DBG_NOW+MPASS, b32/full +WCE), 3 MPASS only, 4 WCE only, 5 = 2 with MPASS at b32 too, 6 v140 (b32 DBG_NOW+MPASS+A16R), 7 = 6 with A16R at b16 too, 0 v221 builds")

# one module per distinct flag set (recipes share identical buckets): cache key and module name from the flags
rep("""    if (b, v) not in _moe_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moe_builds[(b, v)] = load_inline("muse_layer_v227_moe" + (f"_b{b}" if b else "") + ("" if v == 1 else f"_v{v}"),""",
    """    key = (bool(v), tuple(_moe_flags(b, v)))
    if key not in _moe_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moe_builds[key] = load_inline("muse_layer_v227_moe" + "".join("_" + f[2:].replace("=", "").lower() for f in key[1]) + ("" if v else "_v0"),""")
rep("    return _moe_builds[(b, v)]\n", "    return _moe_builds[key]\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
