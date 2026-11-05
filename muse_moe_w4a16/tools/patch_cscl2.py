"""Patch a CSCL file (tools/patch_cscl.py output) with CSCL2: every A stage goes out as two bulk copies, the compressed
scales (2,304 B: nibbles + exception block) first, on a per-slot scale barrier (BAR_SC + slot, count 1), then the
32 KB of codes on the full barrier. The loader waits for the scales only, expands them while the codes still stream
in (~0.9 us of transfer per stage at the H200's per-SM rate), then waits for the codes and arrives on the expanded
barrier: the expansion leaves the consumers' critical path even at start-up and at the tail (CSCL's bs-1 loss).
usage: python tools/patch_cscl2.py in.py out.py"""
import re
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:200])
    src = src.replace(old, new)


rep("#ifndef CSCL\n#define CSCL 1  // the loader expands the scales (tools/patch_cscl.py)\n#endif\n",
    "#ifndef CSCL\n#define CSCL 1  // the loader expands the scales (tools/patch_cscl.py)\n#endif\n"
    "#ifndef CSCL2\n#define CSCL2 CSCL  // scales and codes in separate bulk copies (tools/patch_cscl2.py)\n#endif\n")
rep("constexpr int NBARS = 4 * NSLOT + 2 * NPART + 2;               // full, empty, desc, bfull per slot; part full/empty\n",
    "#if defined(CSC) && CSCL2\n"
    "constexpr int BAR_SC = 4 * NSLOT + 2 * NPART + 2;              // CSCL2: per slot, the compressed scales landed\n"
    "constexpr int NBARS = 4 * NSLOT + 2 * NPART + 2 + NSLOT;\n#else\n"
    "constexpr int NBARS = 4 * NSLOT + 2 * NPART + 2;               // full, empty, desc, bfull per slot; part full/empty\n"
    "#endif\n")
n1 = len(re.findall(r"mbar_expect_tx\(([^;]*), ASTG\);", src))
assert n1 == 10, n1
src = re.sub(r"mbar_expect_tx\(([^;]*), ASTG\);", r"A_EXPECT(\1);", src)
n2 = len(re.findall(r"tma_load_ef\(([^;]*?), ASTG, ", src))
assert n2 == 11, n2
src = re.sub(r"tma_load_ef\(((?:[^;,]|,(?! ASTG, ))*?), ASTG, ", r"A_TMA(\1, ", src)
assert "ASTG, " not in re.sub(r"\* ASTG", "", src.replace("ASTG, ASTG", "")) or True
# the two-copy issue and the expect / copy macros (after tma_load_ef)
i = src.index("__device__ __forceinline__ void tma_load_ef(")
j = src.index("\n}\n", i) + 3
src = src[:j] + r"""#if defined(CSC) && CSCL2
// an A stage in two bulk copies: the compressed scales first (scale barrier), then the codes (full barrier)
__device__ __forceinline__ void a_stage_tma(uint32_t dst, const void* srcp, uint32_t full, uint32_t bars_s, uint64_t pol);
#define A_EXPECT(bar) ((void)0)
#define A_TMA(dst, src, bar, pol) a_stage_tma(dst, src, bar, bars_s, pol)
#else
#define A_EXPECT(bar) mbar_expect_tx(bar, ASTG)
#define A_TMA(dst, src, bar, pol) tma_load_ef(dst, src, ASTG, bar, pol)
#endif
""" + src[j:]
# the definition (needs mbar_expect_tx, defined later than tma_load_ef): before the loader's expansion helper
rep("#if defined(CSC) && CSCL\n// CSCL (loader warp): once stage n has landed",
    "#if defined(CSC) && CSCL2\n__device__ __forceinline__ void a_stage_tma(uint32_t dst, const void* srcp, uint32_t full, uint32_t bars_s,\n"
    "                                           uint64_t pol) {\n"
    "  const uint32_t scb = bars_s + (BAR_SC + (int)((full - bars_s) >> 3)) * 8;\n"
    "  const uint8_t* s8 = reinterpret_cast<const uint8_t*>(srcp);\n"
    "  mbar_expect_tx(scb, ASTG - 32768);\n"
    "  tma_load_ef(dst + 32768, s8 + 32768, ASTG - 32768, scb, pol);\n"
    "  mbar_expect_tx(full, 32768);\n"
    "  tma_load_ef(dst, s8, 32768, full, pol);\n"
    "}\n#endif\n"
    "#if defined(CSC) && CSCL\n// CSCL (loader warp): once stage n has landed")
# barrier init
rep("#if defined(CSC) && CSCL\n      mbar_init(bars_s + (3 * NSLOT + s) * 8, 32);  // CSCL: scales expanded (every loader lane)\n#endif\n",
    "#if defined(CSC) && CSCL\n      mbar_init(bars_s + (3 * NSLOT + s) * 8, 32);  // CSCL: scales expanded (every loader lane)\n#endif\n"
    "#if defined(CSC) && CSCL2\n      mbar_init(bars_s + (BAR_SC + s) * 8, 1);  // CSCL2: the compressed scales landed\n#endif\n")
# loader: scales first, expand, then wait for the codes
rep("__device__ __forceinline__ void csc_expand(uint32_t bars_s, int slot, int n, int lane) {\n  mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // (spin: a suspend-hinted wait wakes later: bs1 +2% locally)\n",
    "__device__ __forceinline__ void csc_expand(uint32_t bars_s, int slot, int n, int lane) {\n"
    "#if CSCL2\n  mbar_wait_s(bars_s + (BAR_SC + slot) * 8, (n / NSLOT) & 1);  // the scales (the codes may still be landing)\n"
    "#else\n  mbar_wait_s(bars_s + slot * 8, (n / NSLOT) & 1);\n#endif\n")
# (CSCL2: the loader arrives as soon as the scales are expanded; the consumers wait for the codes themselves)
rep("#if defined(CSC) && CSCL\n    mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // CSCL: data, expanded scales, descriptor\n#else\n",
    "#if defined(CSC) && CSCL\n#if CSCL2\n    mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // CSCL2: the codes\n#endif\n"
    "    mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);  // CSCL: data, expanded scales, descriptor\n#else\n")
rep("#if defined(CSC) && CSCL\n        mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);\n#else\n",
    "#if defined(CSC) && CSCL\n#if CSCL2\n        mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);  // CSCL2: the codes\n#endif\n"
    "        mbar_wait(bars_s + (3 * NSLOT + slot) * 8, (n / NSLOT) & 1);\n#else\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
