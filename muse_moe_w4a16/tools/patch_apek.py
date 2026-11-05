"""APEK=k (A path, our moe_kernel): the consumer warps' partial-buffer-empty wait once per k posts (post and post_half
share the window logic) instead of every post. The single reducer warp (no RED2) frees buffers in post order, so the
window's latest needed buffer being free implies every earlier one is; phase parity stays unambiguous.
usage: python tools/patch_apek.py in.py out.py"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
old = "  mbar_wait(pempty, ((na / NPART) & 1) ^ 1);\n"
assert s.count(old) == 2, s.count(old)
new = """  {
#ifdef APEK
    // APEK (tools/patch_apek.py): one partial-buffer wait per APEK posts, for the window's latest post
    static_assert(APEK >= 1 && APEK <= NPART, "APEK <= NPART");
#ifdef RED2
#error "APEK needs one in-order reducer"
#endif
    if (na % APEK == 0) {
      const int pm = na + APEK - 1;
      mbar_wait(bars_s + (4 * NSLOT + NPART + pm % NPART) * 8, ((pm / NPART) & 1) ^ 1);
    }
#else
    mbar_wait(pempty, ((na / NPART) & 1) ^ 1);
#endif
  }
"""
s = s.replace(old, new)
open(dst, 'w').write(s)
print('patched', dst)
