"""v396 = v395 + OPCM (knob _OPCM, default 0): the 8 < T <= 32 o-proj on the 12-bit wgemmc (o_c CT tiles) with every
weight unit issued before the PDL wait (prew 10; 12.4 KB tiles: a CTA's ~7.75 units fit the 10-stage ring).
usage: python dev/build_v396.py sub_v395.py sub_v396.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, """        elif _OP8S and 8 < T <= 32:""",
        """        elif _OPCM and 8 < T <= 32:   # v396: 12-bit o-proj, all units before the PDL wait
            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], 10 | (_opc_field(T) << 8), st["nozi"])
        elif _OP8S and 8 < T <= 32:""")
s = rep(s, '_OP8S = int(os.environ.get("MUSE_OP8S", "0"))', '_OP8S = int(os.environ.get("MUSE_OP8S", "0"))\n_OPCM = int(os.environ.get("MUSE_OPCM", "0"))   # v396: 12-bit o-proj for 8 < T <= 32')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
