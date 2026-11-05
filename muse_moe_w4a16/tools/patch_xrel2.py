"""Patch (after patch_xrel with the release warp inlined) the external WGS kernel with OKC_XREL2 (needs -DOKC_XREL=1
-DOKC_WGSDFIN=3): split-unit counts also go through the release warp. A non-finishing share of a split unit (both
phases use designated finishers) adds its partial sums (red.add, as before) and then every consumer warp of its
warpgroup enqueues "count += nst" for the unit's fixup slot (st.release.cta: no GPU-scope release on the consumers);
the release warp publishes those with its batch fence like the doneAs counts. A finisher waits for 4 x the other
shares' stages (one count per warp). The release warp now runs until every consumer warp has finished phase B, and
thread 0 waits for it before the grid barrier (the launch-end resets must not race its last adds).
usage: python tools/patch_xrel2.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\nCUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n",
    "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_XREL2\n#define OKC_XREL2 0\n#endif\n")
rep("  int xrd[16];        // XREL: the warp finished phase A (no more enqueues)\n",
    "  int xrd[16];        // XREL: the warp finished phase A (no more enqueues)\n"
    "  int xrfin;          // XREL2: the release warp published everything and exited\n")
rep("    for (int w = 0; w < 16; ++w) { S.xrh[w] = 0; S.xrd[w] = 0; }\n",
    "    for (int w = 0; w < 16; ++w) { S.xrh[w] = 0; S.xrd[w] = 0; }\n    S.xrfin = 0;\n")
# release warp: decode count entries (negative) as fixup-slot adds
rep("        asm volatile(\"red.relaxed.gpu.global.add.s32 [%0], 1;\\n\" ::\"l\"(p.doneAs + S.xrq[ln][tl & 15]) : \"memory\");\n",
    "      {\n        const int e = S.xrq[ln][tl & 15];\n#if OKC_XREL2\n"
    "        if (e < 0)  // a split share's count: [31] flag, [29] phase B, [16..20] stages, [0..15] slot * 4 + warpgroup\n"
    "          asm volatile(\"red.relaxed.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(wgs_cnt(p, (e >> 29) & 1) + (e & 0xFFFF)), \"r\"((e >> 16) & 31) : \"memory\");\n"
    "        else\n#endif\n"
    "        asm volatile(\"red.relaxed.gpu.global.add.s32 [%0], 1;\\n\" ::\"l\"(p.doneAs + e) : \"memory\");\n      }\n")
rep("    } else if (alld && np == 0) {\n      break;  // every consumer warp finished phase A and nothing is pending (xrd read before xrh: no lost entry)\n    }",
    "    } else if (alld && np == 0) {\n#if OKC_XREL2\n"
    "      if (ln == 0) asm volatile(\"st.release.cta.shared::cta.s32 [%0], %1;\\n\" ::\"r\"(smem_u32(&S.xrfin)), \"r\"(1) : \"memory\");\n#endif\n"
    "      break;  // every consumer warp finished phase A and nothing is pending (xrd read before xrh: no lost entry)\n    }")
# split shares: a non-finisher's count goes through the release warp from the deferred flush (kind 2), one entry per
# warp (each warp's red.adds are ordered before its own st.release.cta enqueue by __syncwarp)
rep("  if (pd.kind == 2) {\n    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(fc), \"r\"(pd.nst) : \"memory\");\n    pd.kind = 0;\n    return;\n  }\n",
    "  if (pd.kind == 2) {\n#if OKC_XREL2\n"
    "    static_assert(OKC_WGSDFIN == 3 && OKC_XREL, \"XREL2: designated finishers in both phases, XREL\");\n"
    "    xrel_enqueue(S, (int)(0x80000000u | ((PB ? 1u : 0u) << 29) | ((uint32_t)pd.nst << 16) | (uint32_t)(pd.slot * 4 + wg)));\n"
    "#else\n"
    "    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(fc), \"r\"(pd.nst) : \"memory\");\n#endif\n"
    "    pd.kind = 0;\n    return;\n  }\n")
rep("  if (wt == 0) { while (ld_acquire(fc) < 16 - pd.nst) __nanosleep(32); }\n",
    "  if (wt == 0) { while (ld_acquire(fc) < (OKC_XREL2 ? 4 : 1) * (16 - pd.nst)) __nanosleep(32); }\n")
# the release warp runs through phase B
rep("#if OKC_XREL\n  if (!PB) xrel_done(S);\n#endif\n", "#if OKC_XREL\n  if (OKC_XREL2 ? PB : !PB) xrel_done(S);\n#endif\n")
# thread 0 waits for the release warp before the grid barrier
rep("  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);\n    __threadfence();\n",
    "  if (tid == 0) {\n    int* bc = p.ctr + 4 + (S.gen & 1);\n#if OKC_WGS && OKC_XREL2\n"
    "    for (;;) {  // the release warp's last count adds are ordered before this launch's barrier arrival\n"
    "      int f;\n      asm volatile(\"ld.acquire.cta.shared::cta.s32 %0, [%1];\\n\" : \"=r\"(f) : \"r\"(smem_u32(&S.xrfin)) : \"memory\");\n"
    "      if (f) break;\n      __nanosleep(64);\n    }\n#endif\n    __threadfence();\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
