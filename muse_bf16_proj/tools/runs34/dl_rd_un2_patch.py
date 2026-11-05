# Drop-in patch for muse_decode_layer's embedded rd copy (UK_SRC in sub_final47.py lineage), from muse_bf16_proj:
#   python3 dl_rd_un2_patch.py <in.py> <out.py>
# Reads <in.py> read-only, writes <out.py>. Every replacement is anchored and asserted unique.
#  1. UN2 (muse_bf16_proj rd code bit 52 -> OPT 33554432): the KUC unit loop unrolled by 2 (#pragma unroll 2 instead of
#     unroll 1); nothing else in the kernel changes. Needs (KUC / ST) % 2 == 0 (qkv: KUC 8, ST 1).
#  2. RD_XLIST gains 4 qkv code words (mt 1, stg 1, wk 16, cs 1, kuc 8). Low bits: base 613 / 741 = NE (OPT 8, no
#     in-loop escape patching; VE = code bit 23 does the escapes) instead of your 229 (LATE_ESC); LEAN = bit 53 (yours).
#     H200 judge evidence from muse_bf16_proj (130+ runs, same-run tuner deltas, us):
#       m=1: 8389221 (613+VE) is 0.18 faster than 8388837 (229+VE); + UN2 (4503599635759717) another 0.17;
#            our best m=1 stack (+TL2 +MX +LEAN, 301741175075766885) ~0.69 faster than 8388837 overall.
#       m=8: 8389349 (741+VE) is 0.19 faster than 8388837; 9007199263130341 (741+VE+LEAN) judge 9.05 us (n=4) vs
#            8389349 9.27 (n=28) vs 8388837 9.55 (n=1).
#     Words: 9007199263130213 = 613+VE+LEAN (m=1, no kernel change needed), 9007199263130341 = 741+VE+LEAN (m=8, no
#     kernel change needed), 13510798890500709 = 613+VE+UN2+LEAN (m=1), 13510798890500837 = 741+VE+UN2+LEAN (m=8).
#     The UN2+LEAN words without TL2 / MX were not run on the H200 by us as such: tune them against the LEAN-only ones.
import sys
SRC, DST = sys.argv[1], sys.argv[2]
s = open(SRC).read()
n0 = len(s.encode())


def sub1(old, new):
    global s
    c = s.count(old)
    assert c == 1, (c, old[:90])
    s = s.replace(old, new)


# 1a. code word bit 52 -> OPT bit 25 (33554432)
sub1("| (((c >> 30) & 1) << 16) | (int)(((c >> 53) & 1) << 30); }",
     "| (((c >> 30) & 1) << 16) | (int)(((c >> 53) & 1) << 30) | (int)(((c >> 52) & 1) << 25); }")
# 1b. the flag
sub1("constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !(OPT & 512);\n",
     "constexpr bool LEAN = (OPT & 1073741824) && !F11 && !EH && XJ == 0 && !(OPT & 512);\n"
     "constexpr bool UN2 = (OPT & 33554432) && KUC > 0 && (KUC / ST) % 2 == 0;   // bf16_proj code bit 52\n")
# 1c. the unit loop
LOOP_BODY = ("for (int n0 = 0; n0 < KUC; n0 += ST) {\n#pragma unroll\nfor (int s = 0; s < ST; s++) step(s, n0 + s);\n"
             "if (n0 == 0) { RDT(1) if constexpr (DEFER) f11d_pass(); }\n}\n")
sub1("if constexpr (KUC > 0) {\nstatic_assert(KUC % ST == 0, \"KUC: whole ST groups\");\n#pragma unroll 1\n" + LOOP_BODY + "} else {",
     "if constexpr (KUC > 0) {\nstatic_assert(KUC % ST == 0, \"KUC: whole ST groups\");\nif constexpr (UN2) {\n#pragma unroll 2\n"
     + LOOP_BODY + "} else {\n#pragma unroll 1\n" + LOOP_BODY + "}\n} else {")
# 2. code words
XL = "#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883) RDX(1, 1, 16, 1, 8, 9007199263129829)"
sub1(XL, XL + " RDX(1, 1, 16, 1, 8, 9007199263130213) RDX(1, 1, 16, 1, 8, 9007199263130341)"
     " RDX(1, 1, 16, 1, 8, 13510798890500709) RDX(1, 1, 16, 1, 8, 13510798890500837)")
open(DST, "w").write(s)
print(f"{SRC} -> {DST}: {n0} -> {len(s.encode())} bytes (+{len(s.encode()) - n0})")
