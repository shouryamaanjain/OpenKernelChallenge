"""Patch a hybrid submission's external WGS kernel with OKC_WGSW2 (off unless -DOKC_WGSW2=1 or the third argument):
RS-wgmma jobs with NTT <= OKC_WGSW2MAX n-tiles keep TWO commit groups in flight (wgmma.wait_group 2 instead of 1).

Why: the steady N16 stage loop (SASS) is ARRIVE, HGMMA, HGMMA(commit), DEPBAR.LE gsb0 1 per 2-step group: a warp waits
for its previous group to retire before it may issue the next, and with 4 warpgroups' groups queued on each SMSP's
tensor core a group's latency exceeds the warp's ~120-cycle decode window, so decode and MMA run mostly serialized
(H200 xlab20: N16 1.12, N24 1.18, N32 1.27 us per 36 KB stage vs 1.04 of DRAM time; the bs256 middle ~182 us ~ decode
+ MMA serialized). Two groups in flight need the A fragments of groups ci - 1 and ci - 2 intact while group ci + 1 is
decoded: af rotates over 4 sets (ci % 4; 8 groups per stage, so the sets also line up across stages), and a stage's x
slot is released one group later (its last group retires behind the next stage's second group).
usage: python tools/patch_wgsw2.py in.py out.py [default] [maxntt] [gs] [inflight]"""
import sys

full = open(sys.argv[1]).read()
dflt = int(sys.argv[3]) if len(sys.argv) > 3 else 0
mx = int(sys.argv[4]) if len(sys.argv) > 4 else 4
gsw = int(sys.argv[5]) if len(sys.argv) > 5 else 1
ww = int(sys.argv[6]) if len(sys.argv) > 6 else 2
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_MS1\n#define OKC_MS1 1\n",
    "#ifndef OKC_WGSW2\n#define OKC_WGSW2 %d  // RS-wgmma: two commit groups in flight for NTT <= OKC_WGSW2MAX (tools/patch_wgsw2.py)\n#endif\n"
    "#ifndef OKC_WGSW2MAX\n#define OKC_WGSW2MAX %d\n#endif\n#ifndef OKC_WGSW2GS\n#define OKC_WGSW2GS %d\n#endif\n"
    "#ifndef OKC_WGSW2W\n#define OKC_WGSW2W %d\n#endif\n#ifndef OKC_MS1\n#define OKC_MS1 1\n" % (dflt, mx, gsw, ww))
rep("  constexpr int GS = OKC_WGSGS;\n  uint32_t af[2][GS][4];",
    "  // WGSW2: OKC_WGSW2GS-step groups, OKC_WGSW2W of them in flight, fragments over 4 sets (ci % 4: the 16 / GS groups\n"
    "  // of a stage line up across stages); otherwise OKC_WGSGS-step groups, one in flight, 2 sets (ci & 1)\n"
    "  constexpr bool W2D = OKC_WGSW2 && NTT <= OKC_WGSW2MAX && !(OKC_MS1 && NTT == 1);\n"
    "  constexpr int GS = W2D ? OKC_WGSW2GS : OKC_WGSGS;\n"
    "  constexpr int AFN = W2D ? 4 : 2;\n"
    "  constexpr int WQ = W2D ? OKC_WGSW2W : 1;\n"
    "  static_assert(!W2D || (WQ < AFN && (16 / GS) % AFN == 0), \"WGSW2: sets\");\n"
    "  uint32_t af[AFN][GS][4];")
rep("          af[ci & 1][jj][0] = bmul2l(r0, sgp); af[ci & 1][jj][1] = bmul2h(r1, sgp);\n"
    "          af[ci & 1][jj][2] = bmul2l(r2, sgp); af[ci & 1][jj][3] = bmul2h(r3, sgp);",
    "          af[ci % AFN][jj][0] = bmul2l(r0, sgp); af[ci % AFN][jj][1] = bmul2h(r1, sgp);\n"
    "          af[ci % AFN][jj][2] = bmul2l(r2, sgp); af[ci % AFN][jj][3] = bmul2h(r3, sgp);")
rep("            WGSMMA<NTT>::mma(d, af[ci & 1][jj][0], af[ci & 1][jj][1], af[ci & 1][jj][2], af[ci & 1][jj][3],",
    "            WGSMMA<NTT>::mma(d, af[ci % AFN][jj][0], af[ci % AFN][jj][1], af[ci % AFN][jj][2], af[ci % AFN][jj][3],")
rep("        wg_commit();\n        wg_wait<1>();\n        }\n        if (ci == 0) {",
    "        wg_commit();\n        wg_wait<WQ>();\n        }\n"
    "        if (ci == WQ - 1) {  // (WGSW2: the previous stage's last group retires behind this stage's WQ-th)")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2], "default OKC_WGSW2 =", dflt, "max NTT", mx)
