"""v391 = v388 + OG8 (knob _OGRID8, default 132): the 1 < T <= 8 sliding o-proj (wgemm, grid launch) uses 132 CTAs instead
of _OGRID (116, tuned for T = 1): beside lean8s's 64 attention CTAs, smaller per-CTA work lets the late-starting CTAs
finish sooner (local v1 s -0.9..-1.4 us; d1 keeps 116).
usage: python dev/build_v391.py SRC(v388) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
old = "        og_ = _OGRID if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else 0\n"
assert s.count(old) == 1
s = s.replace(old, "        og_ = (_OGRID8 if (T > 1 and _OGRID8) else _OGRID) if (T <= 8 and _OGRID and (window or _OGRID_FULL)) else 0\n")
old2 = "_OGRID_FULL = 0\n"
assert s.count(old2) == 1
s = s.replace(old2, "_OGRID_FULL = 0\n_OGRID8 = int(os.environ.get(\"MUSE_OGRID8\", \"132\"))   # v391: 1 < T <= 8 sliding o-proj grid\n")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
