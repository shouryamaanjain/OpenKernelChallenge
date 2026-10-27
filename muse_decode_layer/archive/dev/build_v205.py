"""v205 = base + the unpooler on muse_bf16_proj's wq for 32 < T <= 128 (their H200 candidate at m = 128: NT 128, NWG 1,
CL 1, WS 12, XS 8, DP 1, KQ 4, SO 1 -- the same packing and escape plan as the layer's T = 32 wq config) instead of cuBLAS:
standalone it ties cuBLAS on the H200, but in the layer it is a PDL kernel (weights prefetched as the moe CTAs exit, bnd5
launched behind its trigger), where cuBLAS starts cold and leaves bnd5 cold. Knob: _UKUNP bit 2 (default on).
python build_v205.py base out tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4)\n", "#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4)\n")
rep("_UKUNP = 3   # 8 < T <= 32: the unpooler on muse_bf16_proj's kernels, bf16 out: bit 0 rd for T <= 16, bit 1 wq for 16 < T <= 32",
    "_UKUNP = int(os.environ.get(\"MUSE_UKUNP\", \"7\"))   # the unpooler on muse_bf16_proj's kernels, bf16 out: bit 0 rd for 8 < T <= 16, "
    "bit 1 wq for 16 < T <= 32, bit 2 wq NT 128 for 32 < T <= 128 (PDL, instead of cuBLAS)")
rep("""        _uk_mod().wq_run(st["uk_wq_units"], x, out, st["uk_wq_esc"], st["uk_KB"], st["uk_base"], 32, 1, 1, 16, 8, st["uk_dbg"],
                         (1 << 16) | (4 << 20) | (1 << 24))""", """        nt, ws = (32, 16) if m <= 32 else (128, 12)   # same packing / escape plan (NWG 1, CL 1, KQ 4)
        _uk_mod().wq_run(st["uk_wq_units"], x, out, st["uk_wq_esc"], st["uk_KB"], st["uk_base"], nt, 1, 1, ws, 8, st["uk_dbg"],
                         (1 << 16) | (4 << 20) | (1 << 24))""")
rep("""    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)
    else:
        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["unp"]))""", """    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)
    elif T <= 128 and (_UKUNP & 4) and "uk_wq_units" in st:
        f = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
        _uk_unp(st, moe, f)
    else:
        f = _gemm(st, "unp", moe, torch.empty((T, HIDDEN), device=dev, dtype=_LT_ODT["unp"]))""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
