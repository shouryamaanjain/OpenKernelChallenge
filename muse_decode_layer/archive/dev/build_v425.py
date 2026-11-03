"""v425 GRP: an expert with more than FT_T (64) tokens becomes several fat jobs, and XMOE streamed its weights once PER
JOB (ncu, H100: v32 hot expert 104 tokens -> 684 MB read vs 655 MB, v16 with 67 tokens +28.8 MB; one expert = 28.3 MB).
GRP interleaves a group's jobs unit by unit in the stream-K order: global unit u of a group of n jobs (slots g0..g0+n-1)
maps to job g0 + r % n, unit r / n (r = u - g0 * units_per_job), so the same weight unit is consumed by consecutive units
of one CTA's range and the repeat TMA reads hit L2. Costs: every slot of a group carries the group's mean per-stage cost
(the members after the first weighted by grppct %, default 100), so the cost-space split stays consistent. The x
producer keeps the last two verified jobs to avoid re-polling xready on every alternation. Needs v424 (RTC).
-DOKC_GRP=1 via the knob _XGRP (default 1); _XGRP_PCT -> okc_set_grp() (0 = groups off at run time). usage: python dev/build_v425.py IN OUT"""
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


rep("#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n", "#ifndef OKC_RTC\n#define OKC_RTC 0\n#endif\n#ifndef OKC_GRP\n#define OKC_GRP 0\n#endif\n")
rep("unsigned long long wgsPA, wgsPB;\n", "unsigned long long wgsPA, wgsPB;\nint grppct;\n")
rep("unsigned long long wgsP[2];\n", "unsigned long long wgsP[2];\nint grppct;\n")
rep("int njF, njS;\n", "int njF, njS;\nsigned char jGo[JMAX], jGn[JMAX];   // v425 GRP: a fat job's index in its expert's group, the group's size\n")
rep("S.wgsP[0] = p.wgsPA; S.wgsP[1] = p.wgsPB;\n", "S.wgsP[0] = p.wgsPA; S.wgsP[1] = p.wgsPB;\nS.grppct = p.grppct;\n")
rep("S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);",
    "S.jE[fj + q] = lane; S.jS[fj + q] = off + q * FT_T; S.jC[fj + q] = min(FT_T, tot - q * FT_T);\n"
    "S.jGo[fj + q] = (signed char)(p.grppct > 0 ? q : 0); S.jGn[fj + q] = (signed char)(p.grppct > 0 ? nfj : 1);")
rep("if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; }",
    "if (nsj) { S.jE[sj] = lane; S.jS[sj] = off; S.jC[sj] = tot; S.jGo[sj] = 0; S.jGn[sj] = 1; }")
rep("""#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif
""", """#else
#define WGS_COST(S_, pb_, cnt_) wgs_cost((pb_), (cnt_))
#endif
__device__ __forceinline__ void wgs_umap(const Smem& S, int ubl, int u, int& j, int& ub) {   // v425 GRP: unit -> (job, unit)
const int js = u >> ubl;
#if OKC_GRP
const int n = S.jGn[js];
if (n > 1) { const int g0 = js - S.jGo[js], r = u - (g0 << ubl); j = g0 + r % n; ub = r / n; return; }
#endif
j = js; ub = u & ((1 << ubl) - 1);
}
__device__ __forceinline__ int wgs_jcost(const Smem& S, int pb, int j) {   // v425 GRP: a group's slots share its mean cost
#if OKC_GRP
const int n = S.jGn[j];
if (n > 1) {
const int g0 = j - S.jGo[j];
int c = WGS_COST(S, pb, S.jC[g0]) * 100;
for (int i = 1; i < n; ++i) c += WGS_COST(S, pb, S.jC[g0 + i]) * S.grppct;
const int m = (c + 50 * n) / (100 * n);
return m > 0 ? m : 1;
}
#endif
return WGS_COST(S, pb, S.jC[j]);
}
""")
rep("const int j = u >> ubl, ub = u & ((1 << ubl) - 1);", "int j, ub;\nwgs_umap(S, ubl, u, j, ub);")
rep("const int j = u >> ubl;", "int j, ub_;\nwgs_umap(S, ubl, u, j, ub_);")
rep("int curj = -1, npad = 8;", "int curj = -1, npad = 8, okA = -1, okB = -1;")
rep("if (!pb && !(OKC_WGSX & 8)) { while (ld_acquire(p.xready + j) < (OKC_GATHC ? 2 * npad : npad)) __nanosleep(32); }",
    "if (!pb && !(OKC_WGSX & 8) && j != okA && j != okB) { while (ld_acquire(p.xready + j) < (OKC_GATHC ? 2 * npad : npad)) __nanosleep(32); okB = okA; okA = j; }")
rep("const int j = pd.u >> UBL, ub = pd.u & ((1 << UBL) - 1);", "int j, ub;\nwgs_umap(S, UBL, pd.u, j, ub);")
rep("const int j = u >> UBL, r16 = (u & ((1 << UBL) - 1)) * 16 + wg * 4 + wp;",
    "int j, ub_;\nwgs_umap(S, UBL, u, j, ub_);\nconst int r16 = ub_ * 16 + wg * 4 + wp;")
rep("const int ntt = (S.jC[u >> UBL] + 7) >> 3;", "int jm_, um_;\nwgs_umap(S, UBL, u, jm_, um_);\nconst int ntt = (S.jC[jm_] + 7) >> 3;")
rep("acc += (uint32_t)WGS_COST(S, 0, S.jC[j]) << 9;", "acc += (uint32_t)wgs_jcost(S, 0, j) << 9;")
rep("accB += (uint32_t)WGS_COST(S, 1, S.jC[j]) << 8;", "accB += (uint32_t)wgs_jcost(S, 1, j) << 8;")
rep("const uint32_t cs = (uint32_t)WGS_COST(S, pb, S.jC[lo]);", "const uint32_t cs = (uint32_t)wgs_jcost(S, pb, lo);")
rep("(uint32_t)WGS_COST(S, pb, S.jC[j]);", "(uint32_t)wgs_jcost(S, pb, j);")
rep("void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }\n",
    "void okc_set_costs(int64_t pa, int64_t pb) { g_okc_cA = (unsigned long long)pa; g_okc_cB = (unsigned long long)pb; }\n"
    "static int g_okc_grppct = 100;   // v425 GRP\nvoid okc_set_grp(int64_t pct) { g_okc_grppct = (int)pct; }\n")
rep("p.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;\n", "p.wgsPA = g_okc_cA; p.wgsPB = g_okc_cB;\np.grppct = g_okc_grppct;\n")
full = full[:_a] + src + full[_b:]
rep("void okc_set_costs(int64_t pa, int64_t pb);\n'''", "void okc_set_costs(int64_t pa, int64_t pb);\nvoid okc_set_grp(int64_t pct);\n'''", where="py")
rep('"okc_set_ytok", "okc_set_costs"],', '"okc_set_ytok", "okc_set_costs", "okc_set_grp"],', where="py")
rep('''_XRTC = {}   # v424''', '''_XGRP = int(os.environ.get("MUSE_XGRP", "1"))   # v425: interleave a > 64-token expert's fat jobs (weights read once, L2)
_XGRP_PCT = int(os.environ.get("MUSE_XGRP_PCT", "100"))   # v425: cost weight (%) of a group's later members
_XRTC = {}   # v424''', where="py")
rep(''' + (("-DOKC_RTC=1",) if _XRTC_ON else ())''', ''' + (("-DOKC_RTC=1",) if _XRTC_ON else ()) + (("-DOKC_GRP=1",) if (_XGRP and _XRTC_ON) else ())''', where="py")
rep('''    xsf = xsf + (("-DOKC_RTC=1",) if (_XRTC_ON and xs["sfx"]) else ())   # v424
''', '''    xsf = xsf + (("-DOKC_RTC=1",) if (_XRTC_ON and xs["sfx"]) else ())   # v424
    xsf = xsf + (("-DOKC_GRP=1",) if (_XGRP and _XRTC_ON and xs["sfx"]) else ())   # v425
''', where="py")
rep('''        xe.okc_set_costs(''', '''        xe.okc_set_grp(_XGRP_PCT)   # v425
        xe.okc_set_costs(''', where="py")
open(dst_f, "w").write(full)
print(dst_f, len(full.encode()))
