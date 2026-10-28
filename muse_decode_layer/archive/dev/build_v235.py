"""v235 = v232 + independent wgmma accumulator sets in wgemm (o-proj at T <= 32, T <= 8 unpooler) and wgemmc (pooler +
router at T <= 32) as a template parameter NA (4 sets: k16 step k -> set k; 1 = v232's single chain), chosen per launch
by bit 40 of the prew argument (knob _WGCHAIN: 1 = old single chain). A warpgroup's n8..n32 wgmmas were one dependent
chain (local phase stamps, d1 s o-proj: ~2 us of compute after the data landed for ~9 units x 4 m64n8k16).
usage: build_v235.py sub_v232.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]


def sub1(text, old, new, cnt=1):
    assert text.count(old) == cnt, (old[:90], text.count(old))
    return text.replace(old, new)


ACC_DECL = """    // NA independent accumulator sets (k16 step k -> set k % NA), summed at the flush
    float dk[NA][TN / 2];
    #pragma unroll
    for (int q = 0; q < NA; q++)
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) dk[q][j] = 0.f;
    int nf = 0;
    auto flush = [&](int rb) {
        #pragma unroll
        for (int q = 1; q < NA; q++)
            #pragma unroll
            for (int j = 0; j < TN / 2; j++) { dk[0][j] += dk[q][j]; dk[q][j] = 0.f; }
        fl_stage<TN>(dk[0], fl, rb, nf++, tid, wg, wi, lane);
    };"""
OLD_DECL = """    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    int nf = 0;
    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };"""

# ---- wgemm kernel
k0 = a.index('wgemm_kernel(const __grid_constant__ CUtensorMap xmap')
k1 = a.index('static void make_map_rows', k0)
w = a[k0:k1]
w = sub1(w, OLD_DECL, ACC_DECL)
w = sub1(w, "for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));",
         "for (int k = 0; k < 4; k++) WGS<TN>::mma(dk[k % NA], make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));")
a = a[:k0] + w + a[k1:]
a = sub1(a, "template <int TN, int S, bool ZM = false>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(",
         "template <int TN, int S, bool ZM = false, int NA = 4>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(")
# ---- wgemmc kernel
k0 = a.index('wgemmc_kernel(const __grid_constant__')
k1 = a.index('static void wgemmc_launch', k0)
w = a[k0:k1]
w = sub1(w, OLD_DECL + "\n    uint32_t A0[4][4], A1[4][4];", ACC_DECL + "\n    uint32_t A0[4][4], A1[4][4];")
w = sub1(w, "for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));",
         "for (int k = 0; k < 4; k++) wgmma_rs<TN>(dk[k % NA], A[k], make_desc_k(b0 + k * 32));")
a = a[:k0] + w + a[k1:]
i = a.index('wgemmc_kernel(const __grid_constant__')
i = a.rfind('template <int TN, int S>', 0, i)
a = a[:i] + "template <int TN, int S, int NA = 4>" + a[i + len("template <int TN, int S>"):]
open("/tmp/claude-1000/-home-ubuntu-okc-work-muse-decode-layer/ce622b0b-82ee-4189-b2d6-55bc8657f342/scratchpad/v235_dbg.cu", "w").write(a)
# ---- host launchers: NA from bit 40 of prew (1 = old single chain)
k0 = a.index("template <int TN, int S, bool ZM = false>\nstatic void wgemm_launch(")
k1 = a.index("\n}\n", k0) + 3
wl = a[k0:k1]
wl2 = wl.replace("template <int TN, int S, bool ZM = false>\nstatic void wgemm_launch(", "template <int TN, int S, bool ZM = false, int NA = 4>\nstatic void wgemm_launch(", 1)
assert wl2.count("wgemm_kernel<TN, S, ZM>") >= 1, wl2
wl2 = wl2.replace("wgemm_kernel<TN, S, ZM>", "wgemm_kernel<TN, S, ZM, NA>")
a = a[:k0] + wl2 + a[k1:]
k0 = a.index("template <int TN, int S>\nstatic void wgemmc_launch(")
k1 = a.index("\n}\n", k0) + 3
wl = a[k0:k1]
wl2 = wl.replace("template <int TN, int S>\nstatic void wgemmc_launch(", "template <int TN, int S, int NA = 4>\nstatic void wgemmc_launch(", 1)
assert wl2.count("wgemmc_kernel<TN, S>") == 1, wl2
wl2 = wl2.replace("wgemmc_kernel<TN, S>", "wgemmc_kernel<TN, S, NA>")
a = a[:k0] + wl2 + a[k1:]
open("/tmp/claude-1000/-home-ubuntu-okc-work-muse-decode-layer/ce622b0b-82ee-4189-b2d6-55bc8657f342/scratchpad/v235_dbg2.cu", "w").write(a)
s = s[:m.end()] + a + s[j:]
open(OUT, "w").write(s)
print("stage 1 ok")


# ---- dispatch: NA = 1 when bit 40 of prew is set (old single chain), else 4
def dual(stmt_call, tmpl_old, tmpl_new1, tmpl_new4):
    """stmt_call: 'X_launch<...>(ARGS);' -> '{ if (chain) X<..,1>(ARGS); else X<..,4>(ARGS); }'"""
    assert stmt_call.startswith(tmpl_old)
    rest = stmt_call[len(tmpl_old):]
    return "{ if (chain) " + tmpl_new1 + rest + " else " + tmpl_new4 + rest + " }"


s = open(OUT).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]
# z-mode host function
old = "    wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, nullptr, 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);"
call = old.strip()
a = sub1(a, old, "    const bool chain = (prew >> 40) & 1;\n    " +
         dual(call, "wgemm_launch<8, 6, true>", "wgemm_launch<8, 6, true, 1>", "wgemm_launch<8, 6, true, 4>"))
# wgemm host function (the first occurrence of this block is in wgemm(), the second in wgemmw(): only wgemm())
blk_old = """    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)
    if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);"""
args = "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew"
blk_new = "    const int grid = (int)((prew >> 24) & 0xff);   // 0: all 132 SMs; else that many CTAs with 10 stages (T <= 8)\n" \
          "    const bool chain = (prew >> 40) & 1;   // v235: 1 = one accumulator chain (v232), else 4 sets\n"
for cond, tn, st, extra in (("if (TN == 8 && grid)", 8, 10, ", grid);"), ("else if (TN == 8)", 8, 6, ");"),
                            ("else if (TN == 16)", 16, 6, ");"), ("else if (TN == 24)", 24, 6, ");"), ("else", 32, 6, ");")):
    blk_new += f"    {cond} {{ if (chain) wgemm_launch<{tn}, {st}, false, 1>{args}{extra} else wgemm_launch<{tn}, {st}, false, 4>{args}{extra} }}\n"
blk_new = blk_new.rstrip("\n")
k = a.index("void wgemm(torch::Tensor wpk")
kk = a.index(blk_old, k)
assert kk < a.index("void wgemmw(", k)
a = a[:kk] + blk_new + a[kk + len(blk_old):]
# wgemmc host function
blk_old = """    if (TN == 8 && ssel == 1) wgemmc_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 8 && ssel == 2) wgemmc_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);"""
args = "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);"
blk_new = "    const bool chain = (prew >> 40) & 1;   // v235: 1 = one accumulator chain (v232), else 4 sets\n"
for cond, tn, st in (("if (TN == 8 && ssel == 1)", 8, 8), ("else if (TN == 8 && ssel == 2)", 8, 6), ("else if (TN == 8)", 8, 10),
                     ("else if (TN == 16)", 16, 10), ("else if (TN == 24)", 24, 10), ("else", 32, 10)):
    blk_new += f"    {cond} {{ if (chain) wgemmc_launch<{tn}, {st}, 1>{args} else wgemmc_launch<{tn}, {st}, 4>{args} }}\n"
blk_new = blk_new.rstrip("\n")
a = sub1(a, blk_old, blk_new)
s = s[:m.end()] + a + s[j:]
# ---- kernel_fn: the knob into bit 40 of every wgemm / wgemmz / wgemmc prew argument
old = "_OPC = int(os.environ.get(\"MUSE_OPC\", \"0\"))"
s = sub1(s, old, "_WGCHAIN = 0   # v235: 1 = the small GEMVs' single wgmma accumulator chain (v232); 0 = four independent sets\n" + old)
n0 = s.count("ext.wgemm(") + s.count("ext.wgemmc(") + s.count("ext.wgemmz(")
print("GEMV call sites in python:", s.count("ext.wgemm("), s.count("ext.wgemmc("), s.count("ext.wgemmz("))
for o in ['ext.wgemmc(*st["o_c"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | (_OPCAP << 8) | (_OPS << 16))',
          'ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | (_OPCAP << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))',
          'ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)',
          'ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)',
          'ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)',
          '(_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_PCAP << 8) | ((_PSS if T <= 8 else 0) << 16))']:
    s = sub1(s, o, o[:-1] + " | (_WGCHAIN << 40))")
assert s.count('"muse_layer_v232"') == 1
s = s.replace('"muse_layer_v232"', '"muse_layer_v235"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
