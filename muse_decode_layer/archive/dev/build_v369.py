"""v369 = v363 + XNOFENCE: the moe session's NOFENCE patch (their tools/patch_nofence.py; H200 xlab59 -0.46% total on
bs 32-384, 11 of 12 seeds faster) on the layer's XMOE copy: no fence.acq_rel.gpu before a split unit's read-back (thread
0's GPU-scope acquire of the complete count + the warpgroup barrier already order the partials). Build define
OKC_NOFENCE (knob _XNOFENCE adds -DOKC_NOFENCE=1 to the XMOE module defines).
usage: python3 dev/build_v369.py sub_v363.py sub_v369.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""if (!last) return;
}
asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");
float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;""",
   """if (!last) return;
}
#ifndef OKC_NOFENCE
#define OKC_NOFENCE 0
#endif
if (!OKC_NOFENCE) asm volatile("fence.acq_rel.gpu;\\n" ::: "memory");   // v369: the moe session's NOFENCE
float* fb = wgs_fix(p, PB) + (size_t)(pd.slot * 4 + wg) * WGS_FIXW + wt * 4;""")
rp("""    xsf = xsf + (("-DOKC_XTRIG=0",) if (not _X_XTRIG and xs["sfx"]) else ())   # v336""",
   """    xsf = xsf + (("-DOKC_XTRIG=0",) if (not _X_XTRIG and xs["sfx"]) else ())   # v336
    xsf = xsf + (("-DOKC_NOFENCE=1",) if (_XNOFENCE and xs["sfx"]) else ())   # v369""")
rp("""                _X__ext(tuple(_X__main_defines(_xs)) + _xs)""",
   """                _X__ext(tuple(_X__main_defines(_xs + (("-DOKC_NOFENCE=1",) if (_XNOFENCE and _xs) else ()))) + _xs + (("-DOKC_NOFENCE=1",) if (_XNOFENCE and _xs) else ()))""")
rp('_YTOK = int(os.environ.get("MUSE_YTOK", "1"))', '_XNOFENCE = int(os.environ.get("MUSE_XNOFENCE", "1"))   # v369: the moe session\'s NOFENCE in XMOE\n_YTOK = int(os.environ.get("MUSE_YTOK", "1"))')
open(out, "w").write(s)
print("wrote", out, len(s))
