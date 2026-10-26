"""v97 = v94 + the T <= 8 o-proj GEMV prefetches its whole share (8-stage ring, prew 8) but keeps the 3 us start delay on
sliding layers (v88 dropped the delay and its burst slowed the attention's own L2 reads)."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
rep("""    if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>""", """    const int sov = (int)(prew >> 24);   // ring override (stages)
    prew &= 0xffffff;
    if (TN == 8 && sov == 8) wgemm_launch<8, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 8) wgemm_launch<8, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 16) wgemm_launch<16, 6>""")
rep("""        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((3 << 16) if (T <= 8 and window) else 0))""",
    """        if T <= 8 and _OP8:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], 8 | (8 << 24) | ((3 << 16) if window else 0))
        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], _OPREW | ((3 << 16) if (T <= 8 and window) else 0))""")
rep("""_OPREW = int(os.environ.get("MUSE_OPREW", "6"))""", """_OPREW = int(os.environ.get("MUSE_OPREW", "6"))
_OP8 = int(os.environ.get("MUSE_OP8", "1"))   # T <= 8: o-proj prefetches its whole share (8 stages)""")
src = src.replace("muse_layer_v94", "muse_layer_v97")
open(sys.argv[2], "w").write(src)
print("ok")
