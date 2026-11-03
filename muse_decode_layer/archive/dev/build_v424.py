"""v424 RTC: the XMOE stream-K cost tables (OKC_WGSA / OKC_WGSB, per-stage cost by n-tiles 1..8) become launch parameters
(the moe session's RTCOST idea, written for our embed). The kernel copies p.wgsPA / p.wgsPB into Smem at entry and
wgs_prefix / wgs_stage_at / wgs_cta_of read them there; okc_set_costs(pa, pb) sets the next launches' tables and
_xmoe_run calls it before every launch with _XRTC[bucket] (bucket by T: <= 48 / <= 96 / <= 192 / larger, as the moe
session's), else the compiled defaults. Each captured graph keeps its own tables, so in-job probes can compare table
variants without rebuilding. -DOKC_RTC=1 via the knob _XRTC_ON (default 1). usage: python dev/build_v424.py IN OUT"""
import sys
src_f, dst_f = sys.argv[1], sys.argv[2]
full = open(src_f).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1, where="cuda"):
    global src, full
    if where == "cuda":
        n = src.count(old); assert n == cnt, (n, cnt, old[:120]); src = src.replace(old, new)
    else:
        n = full.count(old); assert n == cnt, (n, cnt, old[:120]); full = full.replace(old, new)


DEF_A = (112, 135, 140, 158, 173, 185, 200, 207)
DEF_B = (100, 104, 115, 123, 132, 144, 156, 174)
assert src.count("#define OKC_WGSA " + ", ".join(map(str, DEF_A)) + "\n") == 1
assert src.count("#define OKC_WGSB " + ", ".join(map(str, DEF_B)) + "\n") == 1
rep("#ifndef OKC_GATHC\n#define OKC_GATHC 0\n#endif\n", "#ifndef OKC_GATHC\n#define OKC_GATHC 0\n#endif\n#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n")
rep("int ytok;\n};\nstruct Smem {", "int ytok;\nunsigned long long wgsPA, wgsPB;\n};\nstruct Smem {")
rep("uint32_t wtot;\nuint32_t wtotB;\n", "uint32_t wtot;\nuint32_t wtotB;\nunsigned long long wgsP[2];\n")
rep("""__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}""", """__device__ __forceinline__ int wgs_cost(int pb, int cnt) {
return (int)(((pb ? WGS_PB : WGS_PA) >> (8 * (((cnt + 7) >> 3) - 1))) & 255ull);
}
#if OKC_RTC
#define WGS_COST(S_, pb_, cnt_) ((int)(((S_).wgsP[(pb_)] >> (8 * ((((cnt_) + 7) >> 3) - 1))) & 255ull))   // v424 RTC
#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif""")
rep("""acc += (uint32_t)wgs_cost(0, S.jC[j]) << 9;
accB += (uint32_t)wgs_cost(1, S.jC[j]) << 8;""", """acc += (uint32_t)WGS_COST(S, 0, S.jC[j]) << 9;
accB += (uint32_t)WGS_COST(S, 1, S.jC[j]) << 8;""")
rep("const uint32_t cs = (uint32_t)wgs_cost(pb, S.jC[lo]);", "const uint32_t cs = (uint32_t)WGS_COST(S, pb, S.jC[lo]);")
rep("(uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)wgs_cost(pb, S.jC[j]);",
    "(uint32_t)((s & ((1 << (9 - pb)) - 1)) + 1) * (uint32_t)WGS_COST(S, pb, S.jC[j]);")
assert src.count("wgs_cost(") == 2, src.count("wgs_cost(")   # the definition and the macro's #else branch
rep("S.preissuedB = 0;\nS.xbuf_ptr = xbuf;\n", "S.preissuedB = 0;\nS.xbuf_ptr = xbuf;\n#if OKC_RTC\nS.wgsP[0] = p.wgsPA; S.wgsP[1] = p.wgsPB;\n#endif\n")
rep("void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }\n", """void okc_set_pdl(int64_t on) { g_okc_pdl = on ? 1 : 0; }
#if OKC_WGS
static unsigned long long g_okc_cA = okc::WGS_PA, g_okc_cB = okc::WGS_PB;   // v424 RTC: the next launches' cost tables
#else
static unsigned long long g_okc_cA = 0, g_okc_cB = 0;
#endif
void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }
""")
rep("p.zero = 0;\n", "p.zero = 0;\np.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;\n")
full = full[:_a] + src + full[_b:]
rep("void okc_set_ytok(int64_t on);\n'''", "void okc_set_ytok(int64_t on);\nvoid okc_set_costs(int64_t pa, int64_t pb);\n'''", where="py")
rep('functions=["okc_run", "okc_set_pdl", "okc_fin", "okc_set_ytok"],', 'functions=["okc_run", "okc_set_pdl", "okc_fin", "okc_set_ytok", "okc_set_costs"],', where="py")
# python: knobs, define assembly (appended last in both places so the extension names match), per-launch tables
rep('''_XFINPP_PRE = int(os.environ.get("MUSE_XFINPP_PRE", "0"))''', '''_XFINPP_PRE = int(os.environ.get("MUSE_XFINPP_PRE", "0"))
_XRTC_ON = int(os.environ.get("MUSE_XRTC", "1"))   # v424: XMOE stream-K cost tables as launch parameters (RTC)
_XRTC_DEF = (''' + repr(DEF_A) + ", " + repr(DEF_B) + ''')   # the compiled OKC_WGSA / OKC_WGSB
_XRTC = {}   # v424: token bucket (0: T <= 48, 1: <= 96, 2: <= 192, 3: larger) -> (phase-A table, phase-B table)''', where="py")
old_x = full[full.index("def _x_extra_defs(xs_sfx):"):]
old_x = old_x[:old_x.index("\n\ndef ")]
assert old_x.rstrip().endswith('else ())'), old_x[-80:]
full = full.replace(old_x, old_x.rstrip() + ''' + (("-DOKC_RTC=1",) if _XRTC_ON else ())''', 1)
rep('''    xsf = xsf + (("-DOKC_EFIN=2",) if (_XEFIN and xs["sfx"]) else ())   # (compiled into every build; runtime-gated)
''', '''    xsf = xsf + (("-DOKC_EFIN=2",) if (_XEFIN and xs["sfx"]) else ())   # (compiled into every build; runtime-gated)
    xsf = xsf + (("-DOKC_RTC=1",) if (_XRTC_ON and xs["sfx"]) else ())   # v424
''', where="py")
rep('''    xe.okc_set_ytok(1 if (_YTOK and _XLFIN) else 0)
''', '''    xe.okc_set_ytok(1 if (_YTOK and _XLFIN) else 0)
    if _XRTC_ON and xs["sfx"]:   # v424 RTC: this launch's stream-K cost tables (captured per graph)
        _ta, _tb = _XRTC.get(0 if T <= 48 else 1 if T <= 96 else 2 if T <= 192 else 3, _XRTC_DEF)
        xe.okc_set_costs(*[sum((int(c) & 255) << (8 * i) for i, c in enumerate(t_)) - (1 << 64) * (int(t_[7]) >= 128) for t_ in (_ta, _tb)])
''', where="py")
open(dst_f, "w").write(full)
print(dst_f, len(full.encode()))
