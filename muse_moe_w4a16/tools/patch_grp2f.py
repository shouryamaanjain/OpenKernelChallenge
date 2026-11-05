"""GRP2F (A path): the two-group phase split puts the first ceil-ish GRP2F/8 of the (sorted) A experts in group 1
instead of the first half (GRP2F=4 reproduces (n + 1) / 2 exactly). A larger group 1 leaves a smaller last group, whose
W13 -> W2 handoff is the one that can still stall at the phase boundary. All four P sites (build_order's early TMA, the
two FAST paths' early TMA, the range assignment) use the same GRP_P(n) so the early unit matches the CTA's first unit.
usage: python tools/patch_grp2f.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()


def rep(a, b, n=1):
    global src
    assert src.count(a) == n, (a[:80], src.count(a))
    src = src.replace(a, b)


rep("constexpr int NEXP = 32;\n", """constexpr int NEXP = 32;
#ifndef GRP2F
#define GRP2F 4  // A path two-group split: group 1 = GRP_P(n) of the n sorted A experts (4 = the first half; patch_grp2f.py)
#endif
#define GRP_P(n) max(1, ((n) * GRP2F + 4) / 8)
""")
rep("      const int P = (n_a + 1) / 2 * NMT1;\n", "      const int P = GRP_P(n_a) * NMT1;\n", 3)
rep("      const int P = (n_a - nwe + 1) / 2 * NMT;  // the first half of the A experts (they are A experts here)\n",
    "      const int P = GRP_P(n_a - nwe) * NMT;  // the first GRP2F/8 of the A experts (they are A experts here)\n")
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
