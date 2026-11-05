"""TIMING EXPERIMENT ONLY (racy, never submit): OKC_XNOREL=1 turns the WGS consumers' GPU-scope releases at unit ends
into relaxed atomics (kind 1 doneAs count, kind 2 split count) and drops the finisher's fence.acq_rel.gpu, to bound
what the unit-end release stalls cost (bench/relcost.py: a GPU-scope release under the TMA stream waits ~11 us on the
H100 for the SM's in-flight loads; CTA-scope ones cost ~0.1 us).  usage: python tools/patch_xnorel.py in.py out.py"""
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
    "#ifndef OKC_XREL\n#define OKC_XREL 0\n#endif\n#ifndef OKC_XNOREL\n#define OKC_XNOREL 0\n#endif\n"
    "#if OKC_XNOREL\n#define XREL_ADD \"red.relaxed.gpu.global.add.s32 [%0], %1;\\n\"\n#else\n"
    "#define XREL_ADD \"red.release.gpu.global.add.s32 [%0], %1;\\n\"\n#endif\n")
# kind 1 (whole phase-A unit) and kind 2 (split share count) inside wgs_flush
rep("    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(p.doneAs + j * 16 + (ub >> 1)), \"r\"(1) : \"memory\");\n    pd.kind = 0;\n    return;\n",
    "    if (wt == 0) asm volatile(XREL_ADD ::\"l\"(p.doneAs + j * 16 + (ub >> 1)), \"r\"(1) : \"memory\");\n    pd.kind = 0;\n    return;\n")
rep("    if (wt == 0) asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(fc), \"r\"(pd.nst) : \"memory\");\n",
    "    if (wt == 0) asm volatile(XREL_ADD ::\"l\"(fc), \"r\"(pd.nst) : \"memory\");\n")
rep("  asm volatile(\"fence.acq_rel.gpu;\\n\" ::: \"memory\");\n  float* fb = wgs_fix(p, PB)",
    "  if (!OKC_XNOREL) asm volatile(\"fence.acq_rel.gpu;\\n\" ::: \"memory\");\n  float* fb = wgs_fix(p, PB)")
rep("    asm volatile(\"atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n\" : \"=r\"(old) : \"l\"(fc), \"r\"(pd.nst) : \"memory\");\n",
    "#if OKC_XNOREL\n    asm volatile(\"atom.relaxed.gpu.global.add.s32 %0, [%1], %2;\\n\" : \"=r\"(old) : \"l\"(fc), \"r\"(pd.nst) : \"memory\");\n#else\n"
    "    asm volatile(\"atom.acq_rel.gpu.global.add.s32 %0, [%1], %2;\\n\" : \"=r\"(old) : \"l\"(fc), \"r\"(pd.nst) : \"memory\");\n#endif\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
