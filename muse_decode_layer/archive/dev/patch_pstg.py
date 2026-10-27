"""Pooler (wgemmc, T <= 32) ring depth as a run-time knob _PSTG (prew bits 16-23; 0 = the default 10 stages): deeper
instantiations TN 8 -> 14 stages (~200 KB smem), TN 16 / 24 / 32 -> 12 (S = 11 would put the flush staging off 16-byte alignment). On the H200 the pooler streams 58.7 MB
at ~3.4-3.9 TB/s with 10 x 13.3 KB in flight per SM (Little's law at ~4.7 us loaded latency); the moe session saw
~220 KB in flight per SM reach 4.85 TB/s.  python patch_pstg.py layer.py out.py tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("""    if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);
    else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr);""",
    """    const bool deep = ((prew >> 16) & 0xff) != 0;   // _PSTG: deeper ring (14 / 12 / 12 stages: 11 would misalign the flush staging)
    const int pw = (int)(prew & 0xffff);
    if (TN == 8 && deep) wgemmc_launch<8, 14>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, pw, eo, es, xr);
    else if (TN == 8) wgemmc_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, pw, eo, es, xr);
    else if (TN == 16 && deep) wgemmc_launch<16, 12>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, pw, eo, es, xr);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, pw, eo, es, xr);
    else if (TN == 24 && deep) wgemmc_launch<24, 12>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, pw, eo, es, xr);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, pw, eo, es, xr);
    else if (deep) wgemmc_launch<32, 12>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, pw, eo, es, xr);
    else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, pw, eo, es, xr);""")
rep("""        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW | (_PCAP << 8))""",
    """        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0], _PREW | (_PCAP << 8) | (_PSTG << 16))""")
rep("""_PREW = int(os.environ.get("MUSE_PREW", "4"))""", """_PREW = int(os.environ.get("MUSE_PREW", "4"))
_PSTG = int(os.environ.get("MUSE_PSTG", "0"))   # pooler (wgemmc) ring: 0 = 10 stages, 1 = 14 / 12 / 12 (TN 8 / 16 / 24-32)""")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_\w+)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"' if m.group(1) != "_pj" else m.group(0), s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
