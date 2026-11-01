"""v370 = v369 + XMERGEF: the moe session's MERGEF (their tools/patch_mergef.py) on the layer's XMOE copy: one full
barrier per ring slot for the weights and the x slice of a stage (the x producer arrives on BW_F + slot, count 2), the
consumers wait once per stage. Build define OKC_MERGEF (knob _XMERGEF adds -DOKC_MERGEF=1, prepare builds it too).
usage: python3 dev/build_v370.py sub_v369.py sub_v370.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp('static_assert(BX_E + WGS_NX <= 24, "WGS barriers");',
   '#ifndef OKC_MERGEF\n#define OKC_MERGEF 0\n#endif\nstatic_assert(BX_E + WGS_NX <= 24, "WGS barriers");\n'
   'static_assert(!OKC_MERGEF || WGS_NX == WGS_NS, "MERGEF: the x and weight rings must have the same slots");')
rp("for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? 1 : k < BX_F ? NW : k < BX_E ? 1 : NW);",
   "for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? (OKC_MERGEF ? 2 : 1) : k < BX_F ? NW : k < BX_E ? 1 : NW);")
rp("uint64_t* bar = S.bars + BX_F + xs;", "uint64_t* bar = S.bars + (OKC_MERGEF ? BW_F : BX_F) + xs;   // v370 MERGEF")
rp("wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);",
   "if (!OKC_MERGEF) wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);")
rp("""    xsf = xsf + (("-DOKC_NOFENCE=1",) if (_XNOFENCE and xs["sfx"]) else ())   # v369""",
   """    xsf = xsf + (("-DOKC_NOFENCE=1",) if (_XNOFENCE and xs["sfx"]) else ())   # v369
    xsf = xsf + (("-DOKC_MERGEF=1",) if (_XMERGEF and xs["sfx"]) else ())   # v370""")
rp("""_X__ext(tuple(_X__main_defines(_xs + (("-DOKC_NOFENCE=1",) if (_XNOFENCE and _xs) else ()))) + _xs + (("-DOKC_NOFENCE=1",) if (_XNOFENCE and _xs) else ()))""",
   """_X__ext(tuple(_X__main_defines(_xs + _x_extra_defs(_xs))) + _xs + _x_extra_defs(_xs))""")
rp("def _xmoe_run(st, pn, ids, wts, moe, data, T):", """def _x_extra_defs(xs_sfx):   # v370: prepare's XMOE build = the runtime default build
    if not xs_sfx:
        return ()
    return (("-DOKC_NOFENCE=1",) if _XNOFENCE else ()) + (("-DOKC_MERGEF=1",) if _XMERGEF else ())


def _xmoe_run(st, pn, ids, wts, moe, data, T):""")
rp('_XNOFENCE = int(os.environ.get("MUSE_XNOFENCE", "1"))', '_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))   # v370: the moe session\'s MERGEF in XMOE\n_XNOFENCE = int(os.environ.get("MUSE_XNOFENCE", "1"))')
open(out, "w").write(s)
print("wrote", out, len(s))
