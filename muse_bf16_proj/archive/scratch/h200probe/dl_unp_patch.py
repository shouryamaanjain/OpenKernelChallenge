#!/usr/bin/env python3
"""Layer patch: unpooler wq config knobs for T 9..16 / 17..32 (default empty = the base file's behaviour).

Adds the given wq instances to the UK module's WQ_LIST and two knobs read by _uk_unp:
  MUSE_UNPC16="nt,ws,xs"  (9 <= T <= 16)      MUSE_UNPC32="nt,ws,xs"  (17 <= T <= 32)
usage: dl_unp_patch.py BASE OUT --inst "16,16,16 32,12,32" [--c16 16,16,16] [--c32 32,12,32] [--rename SFX]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
inst = [tuple(int(v) for v in t.split(",")) for t in arg("--inst").split()]
c16, c32, rename = arg("--c16"), arg("--c32"), arg("--rename")
s = open(base).read()


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


a_ = "#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4) X(32, 1, 3, 16, 16, 1, 4)"
s = rep1(s, a_, a_ + "".join(f" X({nt}, 1, 1, {ws}, {xs}, 1, 4)" for nt, ws, xs in inst))
s = rep1(s, """        nt, ws = (32, 16) if m <= 32 else (128, 12)
        _uk_mod().wq_run(st["uk_wq_units"], x, out, st["uk_wq_esc"], st["uk_KB"], st["uk_base"], nt, 1, 1, ws, 8, st["uk_dbg"],""",
         """        nt, ws, xs = (32, 16, 8) if m <= 32 else (128, 12, 8)
        if m <= 16 and _UNPC16: nt, ws, xs = _UNPC16
        elif m <= 32 and _UNPC32: nt, ws, xs = _UNPC32
        _uk_mod().wq_run(st["uk_wq_units"], x, out, st["uk_wq_esc"], st["uk_KB"], st["uk_base"], nt, 1, 1, ws, xs, st["uk_dbg"],""")
s = rep1(s, '_UNP_RDMAX = int(os.environ.get("MUSE_UNP_RDMAX", "8"))\n',
         '_UNP_RDMAX = int(os.environ.get("MUSE_UNP_RDMAX", "8"))\n'
         '_UNPC16 = tuple(int(v) for v in os.environ.get("MUSE_UNPC16", "%s").split(",") if v)\n'
         '_UNPC32 = tuple(int(v) for v in os.environ.get("MUSE_UNPC32", "%s").split(",") if v)\n' % (c16, c32))
for cfg in (c16, c32):
    if cfg:
        assert tuple(int(v) for v in cfg.split(",")) in inst + [(32, 16, 8)], cfg
if rename:
    s = rep1(s, 'load_inline("muse_layer_v388_uk", ', 'load_inline("muse_layer_v388_uk%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (+%d)" % (len(s.encode()) - len(open(base).read().encode())))
