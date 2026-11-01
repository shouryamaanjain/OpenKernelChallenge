"""v373 = v370 (XMERGEF) + XRBN: the moe session's RBN (tools/patch_rbn.py, their sub_v228): a split unit's finisher
reads back its summed partials k n-tiles at a time (all k loads in flight before the zeroing stores / epilogues)
instead of 2. Knob _XRBN (2 = unchanged; 3 = their candidate) -> -DOKC_RBN=k on the runtime + prepare XMOE builds.
usage: python3 dev/build_v373.py sub_v370.py sub_v373.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""#ifndef OKC_MERGEF
#define OKC_MERGEF 0""", """#ifndef OKC_RBN
#define OKC_RBN 2   // v373: n-tiles per finisher read-back batch (the moe session's RBN)
#endif
#ifndef OKC_MERGEF
#define OKC_MERGEF 0""")
rp("""for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
float4 v[2];
#pragma unroll
for (int k = 0; k < 2; ++k)
if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
for (int k = 0; k < 2; ++k)""", """for (int nt0 = 0; nt0 < ntt; nt0 += OKC_RBN) {
float4 v[OKC_RBN];
#pragma unroll
for (int k = 0; k < OKC_RBN; ++k)
if (nt0 + k < ntt) v[k] = __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + k) * 512));
#pragma unroll
for (int k = 0; k < OKC_RBN; ++k)""")
rp("""    return (("-DOKC_NOFENCE=1",) if _XNOFENCE else ()) + (("-DOKC_MERGEF=1",) if _XMERGEF else ())""",
   """    return (("-DOKC_NOFENCE=1",) if _XNOFENCE else ()) + (("-DOKC_MERGEF=1",) if _XMERGEF else ()) + ((f"-DOKC_RBN={_XRBN}",) if _XRBN != 2 else ())""")
rp("""    xsf = xsf + (("-DOKC_MERGEF=1",) if (_XMERGEF and xs["sfx"]) else ())   # v370""",
   """    xsf = xsf + (("-DOKC_MERGEF=1",) if (_XMERGEF and xs["sfx"]) else ())   # v370
    xsf = xsf + ((f"-DOKC_RBN={_XRBN}",) if (_XRBN != 2 and xs["sfx"]) else ())   # v373""")
i = s.index("\n_XMERGEF = ")
j = s.index("\n", i + 1)
s = s[:j + 1] + '_XRBN = int(os.environ.get("MUSE_XRBN", "3"))   # v373: XMOE finisher read-back batch (2 = alygg77\'s)\n' + s[j + 1:]
open(out, "w").write(s)
print("wrote", out, len(s))
