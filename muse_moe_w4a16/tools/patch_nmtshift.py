"""NMTSH (A path): the per-unit item decode (get_item's A branch, a_item) divided the unit index by NMT = NMT1 or NMT2
picked at run time, so ptxas emitted the generic unsigned division (I2F.RP + MUFU.RCP + F2I + fixups, ~20
instructions) once per 36 KB unit in the producer warp, whose issue slots the two consumer warps of its SM
sub-partition share. NMT1 = 512 and NMT2 = 256: a shift by 9 / 8. LPOOL builds (non-power-of-2 NMT) keep the division.
usage: python tools/patch_nmtshift.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
for ind in ("    ", "  "):
    old = "\n" + ind + "const int oa = j / NMT;\n"
    assert src.count(old) == 1, (ind, src.count(old))
    src = src.replace(old, "\n#if defined(LPOOL) || !defined(NMTSH)\n" + ind + "const int oa = j / NMT;\n#else\n" + ind +
                      "const int oa = j >> (ph == 0 ? 9 : 8);  // NMTSH: NMT1 = 512, NMT2 = 256 (shift, not a run-time division)\n#endif\n")
anchor = "constexpr int NMT1 = 512, NMT2 = 256;"
assert src.count(anchor) == 1
src = src.replace(anchor, anchor + "\nstatic_assert(NMT1 == 512 && NMT2 == 256, \"NMTSH shifts assume 2^9 / 2^8 m-tiles\");")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
