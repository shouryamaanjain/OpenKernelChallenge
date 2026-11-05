"""Patch (last) the external WGS kernel with extra start-up stamps under OKC_DEBUG: DBG2(k) -> dbg[G * 8 + cta * 32 + k]
(thread 0 or a producer lane 0): 0 before the ss zeroing, 1 before wgs_gather, 2 gather loads landed, 3 gather stores
done (CTA_SYNC), 4 gather releases done, 5 x producer's first x TMA, 6 weight producer's first TMA, 7 consumer warp 0's
first stage (both barriers passed).  usage: python tools/patch_dbg2.py in.py out.py"""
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


rep("#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)",
    "#define DBG(k) do { if (OKC_DEBUG && threadIdx.x == 0 && p.dbg) p.dbg[blockIdx.x * 8 + (k)] = gtimer(); } while (0)\n"
    "#define DBG2(k) do { if (OKC_DEBUG && p.dbg) p.dbg[gridDim.x * 8 + blockIdx.x * 32 + (k)] = gtimer(); } while (0)")
rep("  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)\n",
    "  if (tid == 0) DBG2(0);\n  {  // the previous launch's ss copy and barrier counter are the next launch's: zero them now (this CTA's share)\n")
rep("  CTA_SYNC();\n  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind\n",
    "  CTA_SYNC();\n  if (tid == 0) DBG2(1);\n  // phase A's x into xA (this CTA's share of the rows), before the producers start: its x reads do not queue behind\n")
# gather: after the first batch's loads landed (first use of v), stores done, releases done
rep("  CTA_SYNC();\n  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)\n",
    "  CTA_SYNC();\n  if (tid == 0) DBG2(3);\n  if (tid == 0) {  // count this CTA's rows per job (release: the CTA's stores are ordered before by the barrier)\n")
rep("      asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(p.xready + jj), \"r\"(e - q) : \"memory\");\n      q = e;\n    }\n  }\n}",
    "      asm volatile(\"red.release.gpu.global.add.s32 [%0], %1;\\n\" ::\"l\"(p.xready + jj), \"r\"(e - q) : \"memory\");\n      q = e;\n    }\n    DBG2(4);\n  }\n}")
# x producer first x TMA, weight producer first TMA
rep("      uint64_t* bar = S.bars + BX_F + xs;\n      const uint32_t bytes = (uint32_t)npad * 512u;\n",
    "      uint64_t* bar = S.bars + BX_F + xs;\n      if (n == 0) DBG2(5);\n      const uint32_t bytes = (uint32_t)npad * 512u;\n")
rep("      uint64_t* bar = S.bars + BW_F + ws;\n      const unsigned char* src = base",
    "      uint64_t* bar = S.bars + BW_F + ws;\n      if (n == 0) DBG2(6);\n      const unsigned char* src = base")
# consumer warp 0 first stage: after both waits of the first stage of the first segment
rep("    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n",
    "    wgs_wait(S.bars + BX_F + xs, (uint32_t)(seq / WGS_NX) & 1u, 4000000 + seq);\n    if (seq == 0 && threadIdx.x == 0) DBG2(7);\n")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
