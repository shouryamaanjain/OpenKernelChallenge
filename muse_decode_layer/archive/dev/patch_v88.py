"""v88 = v87 + the T <= 8, q_len-1 o-proj GEMV prefetches its whole share (8-stage ring, prew 8, no start delay): with the
attention co-resident with the qkv GEMV the o-proj's weight stream, not the attention, set the critical path."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
rep("""    auto k = wgemm_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);""",
"""    auto k = wgemm_kernel<TN, S>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, 100);""")
rep("""    if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>""", """    const int sov = (int)(prew >> 24);   // ring override (stages)
    prew &= 0xffffff;
    if (TN == 8 && sov == 8) wgemm_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>""")
rep("""        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((3 << 16) if (T <= 8 and window) else 0))""",
"""        if L == 1 and T <= 8 and _COR:
            # the attention runs beside the qkv GEMV: prefetch the o-proj's whole share (8 stages) at once
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW8 | (8 << 24))
        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((3 << 16) if (T <= 8 and window) else 0))""")
rep("""_OPREW = int(os.environ.get("MUSE_OPREW", "6"))""", """_OPREW = int(os.environ.get("MUSE_OPREW", "6"))
_OPREW8 = int(os.environ.get("MUSE_OPREW8", "8"))""")
src = src.replace("muse_layer_v87", "muse_layer_v88")
open(sys.argv[2], "w").write(src)
print("ok")
