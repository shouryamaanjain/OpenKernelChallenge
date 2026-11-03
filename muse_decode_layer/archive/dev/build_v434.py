# v434 OGT: o-proj grid _OGRID16 (fewer CTAs -> free SMs for the early-triggered pooler) for 8 < T <= _OGT (default 8 = off)
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("        og_ = (_OGRID8 if (T > 1 and _OGRID8) else _OGRID) if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else 0\n",
    "        og_ = (_OGRID8 if (T > 1 and _OGRID8) else _OGRID) if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else (_OGRID16 if T <= _OGT else 0)\n")
rep('_OGRID8 = int(os.environ.get("MUSE_OGRID8", "132"))',
    '_OGT = int(os.environ.get("MUSE_OGT", "8"))   # v434: o-proj grid _OGRID16 for 8 < T <= _OGT\n'
    '_OGRID16 = int(os.environ.get("MUSE_OGRID16", "116"))\n'
    '_OGRID8 = int(os.environ.get("MUSE_OGRID8", "132"))')
open(out, "w").write(s)
print(out, len(s.encode()))
