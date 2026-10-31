"""v313 = v310 + consumer-side W-CSC in the embedded XMOE copy (T > 32): the moe session's tools/patch_xcsc.py
(losslessly compressed e4m3 block scales in the WGS weight copies: 36,864 -> 35,072 B per stage, -4.86% of the WGS
weight bytes; a 4-bit nibble per scale in 0x68..0x77 plus a per-stage exception list; consumers expand in registers).
The patch is applied to alygg77's source (6cae49a), slimmed by dev/ext_slim.py like dev/ext/ext_x.py, and the
resulting delta (ext_x.py -> ext_x_csc.py) is applied here as context-anchored hunks. prepare() packs the CSC copies
when every stage fits (else it keeps the uncompressed WGS build); the precompile thread builds the CSC variant.
Knob _X_XCSC (env MUSE_XCSC, default 1; 0 = v310 exactly).
usage: python dev/build_v313.py BASE_SLIM CSC_SLIM   (reads sub_v310.py, writes sub_v313.py)"""
import difflib, sys
SRC, OUT = "sub_v310.py", "sub_v313.py"
base = open(sys.argv[1]).read().split("\n")
csc = open(sys.argv[2]).read().split("\n")
s = open(SRC).read()
CTX = 3
sm = difflib.SequenceMatcher(a=base, b=csc, autojunk=False)
nh = 0
for grp in sm.get_grouped_opcodes(CTX):   # nearby changes share one hunk (their context windows overlap)
    old = "\n".join(base[grp[0][1]:grp[-1][2]])
    new = "\n".join(sum((csc[j1:j2] for _, i1, i2, j1, j2 in grp), []))
    n = s.count(old)
    assert n == 1, (n, old[:300])
    s = s.replace(old, new)
    nh += 1
print("hunks", nh)


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


# the precompile thread builds what _X_prepare will pick (CSC when the copies fit: checked there; a misfit compiles the
# plain build serially, slower but correct)
rep('''    return ("-DOKC_PRMTSC=1",) if prmt else ()


def prepare(weights):''', '''    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    if prmt and _X_XCSC and _X__wgs_on():   # v313: the compressed-scale WGS build (prepare checks the fit)
        sfx = sfx + ("-DOKC_CSC=1",)
    return sfx


def prepare(weights):''')
# knob: env override after the embedded copy sets its default
rep("_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))",
    "_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))\n_X_XCSC = bool(int(os.environ.get(\"MUSE_XCSC\", \"1\")))   # v313: W-CSC (0: v310)")
# the run-time build follows the knob (a probe file can switch it per variant: the CSC copies stay in w[14], w[15]
# and the plain build ignores them)
rep('''    xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])''',
    '''    xsf = xs["sfx"] if _X_XCSC else tuple(d for d in xs["sfx"] if d != "-DOKC_CSC=1")   # v313
    xe = _X__ext(tuple(_X__main_defines(xsf)) + xsf)''')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
