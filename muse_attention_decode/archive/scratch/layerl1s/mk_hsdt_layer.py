# Layer patch (attention session -> muse-decode-layer), on sub_final60e.py: HS_DT = delayed second prologue tile (FB 2) for the
# hidden-sort decode-full instances (d16 f / d32 f; standalone H200 A/B n~10: d16f -1.94, d32f -0.81 us). In the layer the delayed
# tile is issued after the PDL wait (FB == 2 code path is generic) -> an in-layer A/B decides. Knob MUSE_A_HSDT (default 0 = off),
# host bit 57. Size-neutral: deletes attention dispatch paths the production host never selects:
#   - the ONEH block (pt_prefetch bit 22 instances: 4 ONEH + 2 ONEH/D1S) and its host path (MUSE_ONEH_B1, default 0)
#   - the D1F instances (B = 1, K 14, C 16 decode full): production routes decode-1 full to A7 (_A7 = 3)
#   - the FXS C = 7 instances: with _A_FXS >= 3 FXS is B = 16 only, Ca = 8
# usage: python3 mk_hsdt_layer.py <in.py> <out.py>
import sys
s = open(sys.argv[1]).read()
n0 = len(s)


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:120])
    s = s.replace(old, new)


# ---- HS_DT: FB 2 twins of the hidden-sort instances behind bit 57
rep("kern = tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>);\n",
    "kern = ((pt_prefetch >> 57) & 1) ? (tcm ? attn_kernel<1, 3, true, false, true, false, false, 0, 0, false, 2> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2, 0, false, 2> : attn_kernel<1, 3, false, false, true, false, false, 0, 0, false, 2>))"
    " : (tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>));\n")
rep('_A_HSU16 = int(os.environ.get("MUSE_A_HSU16", "8"))\n',
    '_A_HSU16 = int(os.environ.get("MUSE_A_HSU16", "8"))\n_A_HSDT = int(os.environ.get("MUSE_A_HSDT", "0"))\n')
rep("                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])",
    "                         | ((1 << 57) if (_A_HSDT and hs_ok and _A_HSORT and L == 1 and not window) else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])")
# ---- dead: ONEH block (device) + host path
o0 = s.index("if (pt_prefetch & 4194304) {\ncfg.gridDim = dim3(C, K * Hkv * B, 1);\n")
o1 = s.index("}\n", s.index("kern = tcm ? attn_kernel<1, STAGES, true, true, false, true> : attn_kernel<1, STAGES, false, true, false, true>;\n", o0)) + 2
s = s[:o0] + s[o1:]
rep("    elif L == 1 and window and ONEH_B1 and B == 1 and _A_SPLIT is None:\n        Ka, Ca, oneh = 1, 16, True\n", "")
# ---- dead: D1F instances (decode-1 full goes to A7)
rep("if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)\n"
    "kern = tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>;\n", "")
# ---- dead: FXS C = 7 instances (FXS is B = 16, Ca = 8)
rep("&& rope && (C == 8 || C == 7))\nkern = C == 8 ? (((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true>)\n"
    ": (((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 7, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 7, 1, true>);\n",
    "&& rope && C == 8)\nkern = ((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true>;\n")
s = s.replace('_ATTN_NAME = "muse_layer_v375_attn_fxs3"', '_ATTN_NAME = "muse_layer_v375_attn_hsdt"', 1)
open(sys.argv[2], "w").write(s)
print("wrote", sys.argv[2], len(s), "bytes (in", n0, ", delta", len(s) - n0, ")")
