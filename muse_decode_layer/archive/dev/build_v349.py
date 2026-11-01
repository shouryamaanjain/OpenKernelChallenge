"""v349 = v348 + _OPCM: the o-proj for 8 < T <= 32 on the 12-bit wgemmc with its 10-stage ring (12.4 KB tiles: all ~91 KB
of a CTA's o weights in flight before the PDL wait, which the 16 KB bf16 tiles' 6-stage ring cannot hold).
usage: python dev/build_v349.py sub_v348.py sub_v349.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, """        elif _OP8S and 8 < T <= 32:   # v319: 8-stage ring, every weight unit issued before the PDL wait""",
        """        elif _OPCM and 8 < T <= 32:   # v349: 12-bit o-proj, 10-stage ring (every weight unit before the PDL wait)
            ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], _OPCM_PREW | (_opc_field(T) << 8), st["nozi"])
        elif _OP8S and 8 < T <= 32:   # v319: 8-stage ring, every weight unit issued before the PDL wait""")
s = rep(s, """_XMFIN = int(os.environ.get("MUSE_XMFIN", "1"))""", """_OPCM = int(os.environ.get("MUSE_OPCM", "0"))   # v349: 12-bit o-proj for 8 < T <= 32 (local: -1 us at d16 / d32 sliding, +0.8 at d16 full)
_OPCM_PREW = int(os.environ.get("MUSE_OPCM_PREW", "10"))   # v349: its stages issued before the PDL wait
_XMFIN = int(os.environ.get("MUSE_XMFIN", "1"))""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
