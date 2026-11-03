"""v454 OS7: the o-proj at 1 < T <= 8 (grid launches, TN 8) on a 7-stage ring (~127 KB smem instead of ~180 KB) so every CTA
fits beside a lean8s CTA (87 KB) and prefetches during the verify-1 attention (v1 stamps: >= 10% of the 132 CTAs enter only
at the PDL wait and end ~2 us after the median). Host switch: bit 10 of the cdr_set word, set only for 1 < T <= 8 (knob _OS7).
usage: python dev/build_v454.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


a = "(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);"
rep(f"if (TN == 8 && grid) wgemm_launch<8, 10>{a}",
    f"if (TN == 8 && grid) {{ if ((g_cdr >> 10) & 1) wgemm_launch<8, 7>{a} else wgemm_launch<8, 10>{a} }}   // v454 OS7")
rep("""    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1))""",
    """    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1)
                | ((1 << 10) if (_OS7 and 1 < data["config"]["tokens"] <= 8) else 0))""")
rep('_UNPACE = int(os.environ.get("MUSE_UNPACE", ', '_OS7 = int(os.environ.get("MUSE_OS7", "0"))   # v454: 7-stage o-proj ring at 1 < T <= 8\n_UNPACE = int(os.environ.get("MUSE_UNPACE", ')
# odd S: the flush buffer after the 3 x S mbarriers must stay 16-byte aligned (float4 accesses)
rep("unsigned char* fl = (unsigned char*)(wfull + S);", "unsigned char* fl = (unsigned char*)(((uintptr_t)(wfull + S) + 15) & ~(uintptr_t)15);   // v454: 16-B aligned for odd S", 2)
rep("size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (ZM ? ZMU * 256 : 0);", "size_t sm = (size_t)S * STG + 3 * S * 8 + 16 + fl_bytes<TN>() + 1024 + (ZM ? ZMU * 256 : 0);")
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
