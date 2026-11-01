"""v347 = v346 + YBF: the XMOE's WGS phase-B epilogue stores y in bf16 (keell0renz ybf; SGLang keeps the expert output
in bf16) and lfin reads bf16 rows: half the ybuf bytes written by the MoE and read by lfin's critical-path pass.
Knob _XYBF (define OKC_YBF; LFIN only).
usage: python dev/build_v347.py sub_v346.py sub_v347.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:90], src.count(old))
    return src.replace(old, new)


s = rep(s, """st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);""",
        """#if OKC_YBF
st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0), __float2bfloat16(d4[h] * w0));
st_keep_bf16(reinterpret_cast<__nv_bfloat16*>(p.ybuf) + ((size_t)(jst + tk) * HD + n0 + 8), __float2bfloat16(d4[2 + h] * w1));
#else
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
#endif""")
s = rep(s, """    if (q[s] >= 0) {
      const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q[s] * HD) + tid * 2;
      a[s] = __ldcg(src); b[s] = __ldcg(src + 1);""",
        """    if (q[s] >= 0) {
#if OKC_YBF
      const uint4 yr = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(ybuf) + (size_t)q[s] * HD) + tid);
      const float2 y0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.x)), y1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.y));
      const float2 y2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.z)), y3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&yr.w));
      a[s] = make_float4(y0.x, y0.y, y1.x, y1.y); b[s] = make_float4(y2.x, y2.y, y3.x, y3.y);
#else
      const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q[s] * HD) + tid * 2;
      a[s] = __ldcg(src); b[s] = __ldcg(src + 1);
#endif""")
s = rep(s, """p.posg = scratch.size() > 4 ? (int*)scratch[4].data_ptr() : nullptr; p.lfin = p.posg != nullptr;""",
        """p.posg = scratch.size() > 4 ? (int*)scratch[4].data_ptr() : nullptr; p.lfin = p.posg != nullptr;
#ifdef OKC_YBF
#if OKC_YBF
TORCH_CHECK(p.lfin, "OKC_YBF: bf16 ybuf is read by lfin only");
#endif
#endif""")
# define default (near the other v345 defaults)
s = rep(s, "#ifndef OKC_WGSWPR\n#define OKC_WGSWPR 0\n#endif\n", "#ifndef OKC_WGSWPR\n#define OKC_WGSWPR 0\n#endif\n#ifndef OKC_YBF\n#define OKC_YBF 0\n#endif\n")
s = rep(s, """_XWPR = int(os.environ.get("MUSE_XWPR", "1"))   # v345: warp-parallel stage ranges""",
        """_XWPR = int(os.environ.get("MUSE_XWPR", "1"))   # v345: warp-parallel stage ranges
_XYBF = int(os.environ.get("MUSE_XYBF", "1"))   # v347: bf16 ybuf (LFIN only)""")
s = rep(s, """    d += (("-DOKC_WGSWPR=1",) if _XWPR else ())""",
        """    d += (("-DOKC_WGSWPR=1",) if _XWPR else ()) + (("-DOKC_YBF=1",) if (_XYBF and _XLFIN) else ())""")
# probes: extra XMOE builds (knob-override dicts in _X_PRE) compiled in prepare's parallel phase
s = rep(s, """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()""", """        if _xok:
            ths.append(_thx.Thread(target=_xrun))
            ths[-1].start()
            for _ov in _X_PRE:   # v347: probe variants' XMOE builds
                _sv = {k_: globals()[k_] for k_ in _ov}
                globals().update(_ov)
                _kdv = _x_kdefs({"sc6": _x6, "w6": 1, "w": None})[0]
                globals().update(_sv)

                def _xrunv(_kdv=_kdv):
                    try:
                        _X__ext(tuple(_X__main_defines(_xs + _kdv)) + _xs + _kdv)
                    except BaseException as e:
                        errs.append(e)
                ths.append(_thx.Thread(target=_xrunv))
                ths[-1].start()""")
s = rep(s, """_XYBF = int(os.environ.get("MUSE_XYBF", "1"))   # v347: bf16 ybuf (LFIN only)""",
        """_XYBF = int(os.environ.get("MUSE_XYBF", "1"))   # v347: bf16 ybuf (LFIN only)
_X_PRE = ()   # v347 probes: knob-override dicts whose XMOE builds prepare compiles in parallel""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
