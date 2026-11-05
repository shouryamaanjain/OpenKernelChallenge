"""D1_PEK=k (D1K): the consumer warps' partial-buffer-empty wait once per k items instead of every item. The single
reducer warp (NRED 1) frees the buffers in item order, so the window's latest needed buffer being free implies every
earlier one is; mbarrier phase parity stays unambiguous (item ni + k - 1 cannot be posted before this warp posts ni).
usage: python tools/patch_d1pek.py in.py out.py"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
old = "      if (ni >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((ni / NPART) - 1) & 1u);\n"
assert s.count(old) == 1, s.count(old)
new = """#ifdef D1_PEK
      // D1_PEK: one partial-buffer wait per D1_PEK items (tools/patch_d1pek.py): the single reducer frees buffers in
      // item order, so the window's latest needed buffer being free implies every earlier one is
      static_assert(NRED == 1 && NPART >= D1_PEK && D1_PEK >= 1, "D1_PEK: one in-order reducer warp");
      if (ni % D1_PEK == 0) {
        const int pm = ni + D1_PEK - 1 - NPART;
        if (pm >= 0) mbar_wait(bpempty + (pm % NPART) * 8, (uint32_t)(pm / NPART) & 1u);
      }
#else
      if (ni >= NPART) mbar_wait(bpempty + pb * 8, (uint32_t)((ni / NPART) - 1) & 1u);
#endif
"""
s = s.replace(old, new)
open(dst, 'w').write(s)
print('patched', dst)
