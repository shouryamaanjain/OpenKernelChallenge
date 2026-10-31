"""v331 = v330 + (v319 re-applied, default OFF) an 8-stage o-proj ring for 8 < T <= 32 (_OP8S, prew grid field 1 at TN >= 16): every CTA's ~7.75 16-KB
weight units are issued before the PDL wait (6-stage ring + prew 6 left ~1.75 units for after the attention; the H200 TL
put our T 32 o-proj at +6.3 us after the attention vs alygg77's fully prefetched 12-bit one at +4.8).
usage: python dev/build_v319.py   (reads sub_v330.py, writes sub_v331.py)"""
SRC, OUT = "sub_v330.py", "sub_v331.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


rep("""    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
}""", """    else if (TN == 16 && grid) wgemm_launch<16, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);   // v319: 8 stages
    else if (TN == 16) wgemm_launch<16, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24 && grid) wgemm_launch<24, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (TN == 24) wgemm_launch<24, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else if (grid) wgemm_launch<32, 8>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
    else wgemm_launch<32, 6>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew);
}""")
# python: 8 < T <= 32 o-proj on the 8-stage ring with every unit pre-wait
rep("""        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))""",
    """        elif _OP8S and 8 < T <= 32:   # v319: 8-stage ring, every weight unit issued before the PDL wait
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], 8 | (_opc_field(T) << 8) | (1 << 24))
        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, qz if qz is not None else _NOZERO[0], (10 if og_ else _OPREW) | (_opc_field(T) << 8) | ((_ODELAY << 16) if (T <= _ODELAY_MAXT and window) else 0) | (og_ << 24))""")
rep('_OPREW = int(os.environ.get("MUSE_OPREW", "6"))', '_OPREW = int(os.environ.get("MUSE_OPREW", "6"))\n_OP8S = int(os.environ.get("MUSE_OP8S", "0"))   # v319: 8 < T <= 32 o-proj on an 8-stage ring, all units pre-wait')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
