"""D1_PFW2 (D1K, on top of D1_PFW): the aux warps' L2 pre-fill also covers this call's E zbuf rows (64 lines each).
The W2 reducers write z in whole 32-B sectors (no fill needed), but the combine POLLS those rows from the end of its
own units on, and after the judge's flush a row that is not written yet sits in DRAM: the poll's first load is a DRAM
miss (~0.7-1 us at the tail) and the row's arrival is seen one round trip later (H200 lab178: poll exit - last
reduction 0.51 / 0.77 / 1.28 us min / med / max). With the lines in L2 every poll is an L2 hit. Default off = the
D1_PFW block unchanged. usage: python tools/patch_d1pfw2.py in.py out.py"""
import sys

src = open(sys.argv[1]).read()
OLD = """      const int ni = E * 64, ns = D1_SSPR * E * 8;
      for (int i = b * 32 + lane; i < ni + ns; i += G * 32) {
        const char* a;
        if (i < ni) {
          a = reinterpret_cast<const char*>(p.inter + (size_t)(par * 8 + M.slot[i >> 6]) * HD) + (i & 63) * 128;
        } else {"""
NEW = """      const int ni = E * 64, ns = D1_SSPR * E * 8;
#ifdef D1_PFW2
      const int nz = E * 64;  // D1_PFW2: this call's zbuf rows (polled by the combine before they are written)
#else
      constexpr int nz = 0;
#endif
      for (int i = b * 32 + lane; i < ni + ns + nz; i += G * 32) {
        const char* a;
        if (i < ni) {
          a = reinterpret_cast<const char*>(p.inter + (size_t)(par * 8 + M.slot[i >> 6]) * HD) + (i & 63) * 128;
        } else if (i >= ni + ns) {
          const int j = i - ni - ns;
          a = reinterpret_cast<const char*>(p.zbuf + (size_t)(par * 8 + M.slot[j >> 6]) * HD) + (j & 63) * 128;
        } else {"""
assert src.count(OLD) == 1, src.count(OLD)
src = src.replace(OLD, NEW)
open(sys.argv[2], "w").write(src)
print("patched", sys.argv[2])
