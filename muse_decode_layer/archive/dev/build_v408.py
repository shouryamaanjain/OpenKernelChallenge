"""v408 FINPP (the moe session's tools/patch_finpp.py, ported to the layer's XMOE embed): the WGS split-unit finisher
reads back its fixup partials two n-tiles at a time, and the next pair's loads go out before the current pair's zeroing
stores and epilogue (other fixup tiles: no aliasing), so the L2 round trips overlap the epilogue instead of queueing
behind the SM's in-flight weight bytes one pair at a time. -DOKC_FINPP=1 via _x_extra_defs (knob _XFINPP);
_XFINPP_PRE 1 also builds the opposite variant in prepare's parallel phase (for in-job A/B probes).
usage: python3 dev/build_v408.py src.py out.py"""
import sys

src_f, out_f = sys.argv[1:3]
full = open(src_f).read()
a = full.index("\n_X_CUDA_SRC = r'''") + 1
b = full.index("\n'''", a) + 1
src = full[a:b]


def rep_src(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:120])
    src = src.replace(old, new)


rep_src("""#ifndef OKC_NOFENCE
#define OKC_NOFENCE 0
#endif
""", """#ifndef OKC_NOFENCE
#define OKC_NOFENCE 0
#endif
#ifndef OKC_FINPP
#define OKC_FINPP 0
#endif
""")
rep_src("""const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
for (int nt0 = 0; nt0 < ntt; nt0 += OKC_RBN) {""", """const int ntt = (S.jC[j] + 7) >> 3, r16 = ub * 16 + wg * 4 + wp;
#if OKC_FINPP
{
float4 v[2], w[2];
#pragma unroll
for (int k = 0; k < 2; ++k) v[k] = k < ntt ? __ldcg(reinterpret_cast<const float4*>(fb + k * 512)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 1
for (int nt0 = 0; nt0 < ntt; nt0 += 2) {
#pragma unroll
for (int k = 0; k < 2; ++k)
w[k] = nt0 + 2 + k < ntt ? __ldcg(reinterpret_cast<const float4*>(fb + (nt0 + 2 + k) * 512)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
for (int k = 0; k < 2; ++k)
if (nt0 + k < ntt) {
*reinterpret_cast<float4*>(fb + (nt0 + k) * 512) = make_float4(0.f, 0.f, 0.f, 0.f);
const float d4[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
wgs_epi_tile<PB>(p, S, j, r16, nt0 + k, d4);
}
v[0] = w[0];
v[1] = w[1];
}
}
if (false)
#endif
for (int nt0 = 0; nt0 < ntt; nt0 += OKC_RBN) {""")
s = full[:a] + src + full[b:]


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("""    return (("-DOKC_NOFENCE=1",) if _XNOFENCE else ()) + (("-DOKC_MERGEF=1",) if _XMERGEF else ()) + ((f"-DOKC_RBN={_XRBN}",) if _XRBN != 2 else ())
""", """    return (("-DOKC_NOFENCE=1",) if _XNOFENCE else ()) + (("-DOKC_MERGEF=1",) if _XMERGEF else ()) + ((f"-DOKC_RBN={_XRBN}",) if _XRBN != 2 else ()) + (("-DOKC_FINPP=1",) if _XFINPP else ())
""")
rep("""    xsf = xsf + ((f"-DOKC_RBN={_XRBN}",) if (_XRBN != 2 and xs["sfx"]) else ())
""", """    xsf = xsf + ((f"-DOKC_RBN={_XRBN}",) if (_XRBN != 2 and xs["sfx"]) else ())
    xsf = xsf + (("-DOKC_FINPP=1",) if (_XFINPP and xs["sfx"]) else ())
""")
rep("""        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()
""", """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()
        if _xok and _XFINPP_PRE:   # v408: the opposite FINPP variant too (in-job A/B probes)
            def _xrun2():
                global _XFINPP
                try:
                    _xd = _xs + _x_extra_defs(_xs)
                    _xd = tuple(f for f in _xd if f != "-DOKC_FINPP=1") + (() if _XFINPP else ("-DOKC_FINPP=1",))
                    _X__ext(tuple(_X__main_defines(_xd)) + _xd)
                except BaseException as e:
                    errs.append(e)
            ths.append(_thx.Thread(target=_xrun2))
            ths[-1].start()
""")
rep("""_XMERGEF = int(os.environ.get("MUSE_XMERGEF", """, """_XFINPP = int(os.environ.get("MUSE_XFINPP", "1"))   # v408: the moe session's FINPP in the XMOE embed
_XFINPP_PRE = int(os.environ.get("MUSE_XFINPP_PRE", "0"))
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", """)
open(out_f, "w").write(s)
compile(s, out_f, "exec")
print("wrote", out_f, len(s.encode()))
