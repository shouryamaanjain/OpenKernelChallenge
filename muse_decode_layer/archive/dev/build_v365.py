"""v365 = v363 + U8C: the T <= 8 non-z unpooler (verify 1: T = 8; the z-mode T = 1 path is unchanged) runs on our 12-bit
compressed unpooler tiles (wgemmc on unp_c, 6.3 MB for the 1024-row slice) instead of the uncompressed bf16 tiles
(wgemm on unpooler_t, 8.4 MB). Knob _U8C (1 = on).
usage: python3 dev/build_v365.py sub_v363.py sub_v365.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""    elif T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)
""", """    elif T <= 8 and _U8C and plz is None:   # v365: 12-bit tiles for the 1024-row slice
        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW, st["nozi"])
    elif T <= 8:
        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)
""")
rp('_YTOK = int(os.environ.get("MUSE_YTOK", "1"))   # v363: token-major ybuf, lfin rows from topk_ids (no posg round trip)\n',
   '_YTOK = int(os.environ.get("MUSE_YTOK", "1"))   # v363: token-major ybuf, lfin rows from topk_ids (no posg round trip)\n'
   '_U8C = int(os.environ.get("MUSE_U8C", "1"))   # v365: T <= 8 non-z unpooler on the 12-bit tiles (wgemmc)\n')
open(out, "w").write(s)
print("wrote", out, len(s))
