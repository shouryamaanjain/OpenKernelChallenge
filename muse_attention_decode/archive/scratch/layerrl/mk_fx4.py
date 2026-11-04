# Layer patch on top of f56stg.py: FX4 = the d16 s FXS path with a 4-slot ring (STAGES 4, FB 0): tiles 0-2 gathered before the PDL
# wait (in-layer pre-wait slack ~8 us), tile 3 in the loop overlapping tiles 0-2's compute. Knob MUSE_A_FX4=1 (host bit 58).
import sys
src = open(sys.argv[1]).read()
def rep(old, new, count=1):
    global src
    n = src.count(old); assert n == count, (n, old[:90]); src = src.replace(old, new)
rep(": (((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 7, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 7, 1, true>);\n",
    ": (((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 7, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 7, 1, true>);\n"
    "if (((pt_prefetch >> 58) & 1) && l1st == STAGES && window != 0 && tcm && !(pt_prefetch & 4194304) && K == 1 && Hkv == 2 && page_shift == 0 && rope && C == 8) kern = attn_kernel<1, STAGES, true, false, false, false, false, 8, 1, true>;\n")
rep("_A_STG = int(os.environ.get(\"MUSE_A_STG\", \"0\"))", "_A_STG = int(os.environ.get(\"MUSE_A_STG\", \"0\"))\n_A_FX4 = int(os.environ.get(\"MUSE_A_FX4\", \"0\"))")
rep("(((1024 | (1 << 46) | ((1 << 47) if _A_FXS in (2, 4) else 0) |",
    "((((0 if _A_FX4 else 1024) | (1 << 46) | ((1 << 47) if (_A_FXS in (2, 4) and not _A_FX4) else 0) | ((1 << 58) if _A_FX4 else 0) |")
rep('_ATTN_NAME = "muse_layer_v375_attn_fxs3_stg"', '_ATTN_NAME = "muse_layer_v375_attn_fxs3_stgx"')
open(sys.argv[2], "w").write(src); print("wrote", sys.argv[2], len(src))
